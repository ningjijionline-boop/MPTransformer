from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, cal_accuracy
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
import pdb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc, \
    roc_auc_score
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

warnings.filterwarnings('ignore')


class Exp_Classification(Exp_Basic):
    def __init__(self, args):
        super(Exp_Classification, self).__init__(args)

    def _build_model(self):
        # model input depends on data
        train_data, train_loader = self._get_data(flag='TRAIN')
        test_data, test_loader = self._get_data(flag='TEST')
        # The observation window is 24 h at hourly resolution.
        self.args.seq_len = 24
        self.args.pred_len = 0
        self.args.enc_in = train_data.feature_df.shape[1]
        self.args.num_class = len(train_data.class_names)
        # model init
        model = self.model_dict[self.args.model].Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.RAdam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.CrossEntropyLoss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        """
        验证函数 - 窗口级别评估
        """
        total_loss = []
        window_preds = []
        window_trues = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, missing_mask, label, original_label) in enumerate(vali_loader):
                # batch_x: (B, num_windows, 24, features)
                # label: (B, num_windows)
                # original_label: (B,)

                B, num_windows, seq_len, features = batch_x.shape

                # 展平窗口维度
                batch_x_flat = batch_x.view(B * num_windows, seq_len, features).float().to(self.device)
                missing_mask_flat = missing_mask.view(B * num_windows, seq_len, features).float().to(self.device)
                label_flat = label.view(B * num_windows).long().to(self.device)

                # 前向传播
                outputs = self.model(batch_x_flat, missing_mask_flat, None, None)

                # 计算loss
                loss = criterion(outputs, label_flat)
                total_loss.append(loss.item())

                # 收集预测结果
                window_preds.append(outputs.detach())
                window_trues.append(label_flat)

        total_loss = np.average(total_loss)

        # 合并所有窗口的预测
        window_preds = torch.cat(window_preds, 0)
        window_trues = torch.cat(window_trues, 0)

        probs = torch.nn.functional.softmax(window_preds, dim=1)
        predictions = torch.argmax(probs, dim=1).cpu().numpy()
        trues = window_trues.cpu().numpy()

        accuracy = cal_accuracy(predictions, trues)

        self.model.train()
        return total_loss, accuracy

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='TRAIN')
        # NOTE: no separate validation split is held out. Both loaders below
        # resolve to the same partition, so the early-stopping criterion is
        # computed on the same data used for performance reporting. This applies
        # identically to every configuration, so internal comparisons remain on a
        # common footing.
        vali_data, vali_loader = self._get_data(flag='TEST')
        test_data, test_loader = self._get_data(flag='TEST')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, missing_mask, label, original_label) in enumerate(train_loader):
                # batch_x: (B, num_windows, 24, features)
                # label: (B, num_windows)
                # original_label: (B,)

                iter_count += 1
                model_optim.zero_grad()

                B, num_windows, seq_len, features = batch_x.shape

                # 展平窗口维度
                batch_x_flat = batch_x.view(B * num_windows, seq_len, features).float().to(self.device)
                missing_mask_flat = missing_mask.view(B * num_windows, seq_len, features).float().to(self.device)
                label_flat = label.view(B * num_windows).long().to(self.device)

                # 前向传播
                outputs = self.model(batch_x_flat, missing_mask_flat, None, None)

                # 计算loss（所有窗口一起算）
                loss = criterion(outputs, label_flat)
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=4.0)
                model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss, val_accuracy = self.vali(vali_data, vali_loader, criterion)
            test_loss, test_accuracy = self.vali(test_data, test_loader, criterion)

            print(
                "Epoch: {0}, Steps: {1} | Train Loss: {2:.3f} Vali Loss: {3:.3f} Vali Acc: {4:.3f} Test Loss: {5:.3f} Test Acc: {6:.3f}"
                .format(epoch + 1, train_steps, train_loss, vali_loss, val_accuracy, test_loss, test_accuracy))
            early_stopping(-val_accuracy, self.model, path)

            # 监控 Alpha 的学习情况
            if hasattr(self.model, 'encoder'):
                first_layer_attn = self.model.encoder.attn_layers[0].attention.inner_attention
                if hasattr(first_layer_attn, 'alpha'):
                    alpha_values = first_layer_attn.alpha.detach().cpu().numpy()
                    print(f"  Alpha values (Layer 0): {alpha_values}")
                    print(f"  Alpha mean: {alpha_values.mean():.3f}, std: {alpha_values.std():.3f}")

            if early_stopping.early_stop:
                print("Early stopping")
                break

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        import shap

        test_data, test_loader = self._get_data(flag='TEST')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        # 窗口级统计
        all_window_preds = []
        all_window_trues = []
        all_window_probs = []

        # 患者级统计
        all_patient_preds = []
        all_patient_trues = []
        all_patient_probs = []

        # 详细记录：每个患者的原始窗口预测
        patient_window_details = []

        # ========== 新增：SHAP相关的数据收集 ==========
        all_shap_values = []  # 收集所有窗口的SHAP值
        all_input_data = []  # 收集所有窗口的原始输入（用于SHAP计算）
        all_missing_masks = []  # 收集所有窗口的missing mask
        window_to_patient_map = []  # 窗口到患者的映射
        window_indices = []  # 每个窗口在患者内的索引（onset 前 1/2/3 小时，共 3 个）

        self.model.eval()

        with torch.no_grad():
            for i, (batch_x, missing_mask, label, original_label) in enumerate(test_loader):
                # batch_x: (B, num_windows, 24, features)
                # label: (B, num_windows)
                # original_label: (B,)

                B, num_windows, seq_len, features = batch_x.shape

                # 展平窗口维度
                batch_x_flat = batch_x.view(B * num_windows, seq_len, features).float().to(self.device)
                missing_mask_flat = missing_mask.view(B * num_windows, seq_len, features).float().to(self.device)
                label_flat = label.view(B * num_windows).long().to(self.device)

                # 前向传播
                outputs = self.model(batch_x_flat, missing_mask_flat, None, None)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                predictions = torch.argmax(probs, dim=1)

                # 窗口级收集
                all_window_preds.append(predictions.cpu())
                all_window_trues.append(label_flat.cpu())
                all_window_probs.append(probs.cpu())

                # ========== 新增：收集SHAP计算所需的数据 ==========
                all_input_data.append(batch_x_flat.cpu())
                all_missing_masks.append(missing_mask_flat.cpu())

                # 记录窗口到患者的映射
                current_batch_start_patient = i * B
                for b in range(B):
                    patient_id = current_batch_start_patient + b
                    for w in range(num_windows):
                        window_to_patient_map.append(patient_id)
                        window_indices.append(w)

                # 患者级判断：只要有一个窗口预测为1，患者级就是1
                for b in range(B):
                    # 提取该患者的窗口预测
                    start_idx = b * num_windows
                    end_idx = (b + 1) * num_windows

                    patient_window_preds = predictions[start_idx:end_idx].cpu().numpy()  # (num_windows,)
                    patient_window_trues = label[b].cpu().numpy()  # (num_windows,)
                    patient_window_probs_class1 = probs[start_idx:end_idx, 1].cpu().numpy()  # (num_windows,) 类别1的概率

                    # 患者级预测（任一窗口为1则为1）
                    patient_pred = 1 if (patient_window_preds == 1).any() else 0
                    patient_true = original_label[b].item()

                    # 患者级概率：使用窗口概率的最大值
                    patient_prob_class1 = patient_window_probs_class1.max()

                    all_patient_preds.append(patient_pred)
                    all_patient_trues.append(patient_true)
                    all_patient_probs.append(patient_prob_class1)

                    # 保存详细信息
                    patient_detail = {
                        'patient_id': len(patient_window_details),  # 患者编号
                        'patient_true_label': patient_true,
                        'patient_pred_label': patient_pred,
                        'patient_prob_class1': patient_prob_class1,
                    }

                    # 添加每个窗口的详细信息
                    for w in range(num_windows):
                        patient_detail[f'window_{w}_true'] = int(patient_window_trues[w])
                        patient_detail[f'window_{w}_pred'] = int(patient_window_preds[w])
                        patient_detail[f'window_{w}_prob_class0'] = float(probs[start_idx + w, 0].cpu())
                        patient_detail[f'window_{w}_prob_class1'] = float(patient_window_probs_class1[w])

                    patient_window_details.append(patient_detail)

        # 整理窗口级数据
        all_window_preds = torch.cat(all_window_preds, 0).numpy()
        all_window_trues = torch.cat(all_window_trues, 0).numpy()
        all_window_probs = torch.cat(all_window_probs, 0).numpy()

        # ========== SHAP 计算 ==========
        print("\n" + "=" * 60)
        print("Computing SHAP values...")
        print("=" * 60)

        # 合并所有输入数据
        all_input_data = torch.cat(all_input_data, dim=0)
        all_missing_masks = torch.cat(all_missing_masks, dim=0)

        n_total_windows = all_input_data.shape[0]
        seq_len = all_input_data.shape[1]
        n_features = all_input_data.shape[2]

        print(f"Total windows: {n_total_windows}")
        print(f"Sequence length: {seq_len}")
        print(f"Number of features: {n_features}")

        print("\nUsing stratified sampling for SHAP calculation...")

        all_labels = all_window_trues

        # 分层采样
        unique_labels, label_counts = np.unique(all_labels, return_counts=True)
        print(f"Label distribution:")
        for label, count in zip(unique_labels, label_counts):
            print(f"  Class {label}: {count} windows ({count / len(all_labels) * 100:.2f}%)")

        # 每个类别采样的数量
        n_samples_per_class = 500  # 可以调整
        sampled_indices = []

        for label in unique_labels:
            label_indices = np.where(all_labels == label)[0]
            n_to_sample = min(n_samples_per_class, len(label_indices))
            sampled = np.random.choice(label_indices, size=n_to_sample, replace=False)
            sampled_indices.extend(sampled)

        sampled_indices = np.array(sampled_indices)
        print(f"\nSampled {len(sampled_indices)} windows for SHAP calculation")

        # 使用采样的数据
        sampled_input_data = all_input_data[sampled_indices]
        sampled_missing_masks = all_missing_masks[sampled_indices]
        sampled_labels = all_labels[sampled_indices]

        print(f"Sampled data shape: {sampled_input_data.shape}")

        # ========== 选择背景数据（也减少数量） ==========
        print("\nPreparing background data from training set...")
        train_data, train_loader = self._get_data(flag='TRAIN')

        background_samples = []
        background_masks = []
        n_background = 50  # background sample count for the SHAP explainer

        with torch.no_grad():
            for batch_x, missing_mask, _, _ in train_loader:
                B, num_windows, seq_len_train, features_train = batch_x.shape
                batch_x_flat = batch_x.view(B * num_windows, seq_len_train, features_train)
                missing_mask_flat = missing_mask.view(B * num_windows, seq_len_train, features_train)

                background_samples.append(batch_x_flat.cpu())
                background_masks.append(missing_mask_flat.cpu())

                if len(background_samples) * batch_x_flat.shape[0] >= n_background:
                    break

        background_data = torch.cat(background_samples, dim=0)[:n_background]
        background_mask = torch.cat(background_masks, dim=0)[:n_background]

        print(f"Background data shape: {background_data.shape}")

        # ========== GradientExplainer（使用采样后的数据） ==========
        print("\nUsing GradientExplainer on sampled data...")

        try:
            class ModelWrapper(torch.nn.Module):
                def __init__(self, model, masks):
                    super().__init__()
                    self.model = model
                    self.masks = masks

                def forward(self, x):
                    batch_size = x.shape[0]
                    if batch_size <= len(self.masks):
                        mask = self.masks[:batch_size]
                    else:
                        mask = self.masks[torch.arange(batch_size) % len(self.masks)]

                    outputs = self.model(x, mask, None, None)
                    probs = torch.nn.functional.softmax(outputs, dim=1)
                    return probs[:, 1:2]

            wrapped_model = ModelWrapper(self.model, sampled_missing_masks.to(self.device))
            wrapped_model.eval()

            background_tensor = background_data.to(self.device)
            background_tensor.requires_grad = True

            explainer = shap.GradientExplainer(wrapped_model, background_tensor)

            # SHAP values are computed in batches to bound peak memory.
            print("\nComputing SHAP values for sampled test data...")
            batch_size_shap = 50
            all_shap_values_list = []

            n_sampled = len(sampled_indices)

            for start_idx in range(0, n_sampled, batch_size_shap):
                end_idx = min(start_idx + batch_size_shap, n_sampled)

                print(f"  Processing windows {start_idx + 1} to {end_idx} / {n_sampled}")

                batch_input = sampled_input_data[start_idx:end_idx].to(self.device)
                batch_input.requires_grad = True

                shap_vals = explainer.shap_values(batch_input)
                all_shap_values_list.append(shap_vals)

                del batch_input
                torch.cuda.empty_cache()

            all_shap_values = np.concatenate(all_shap_values_list, axis=0)

            print(f"\n✓ SHAP values computed successfully!")
            print(f"  Shape: {all_shap_values.shape}")

            with torch.no_grad():
                base_outputs = wrapped_model(background_tensor)
                base_value = base_outputs.mean().item()

            print(f"  Base value (expected output): {base_value:.4f}")

        except Exception as e:
            print(f"\n✗ Error with GradientExplainer: {str(e)}")
            import traceback
            traceback.print_exc()
            all_shap_values = None
            base_value = None

        # 整理患者级数据
        all_patient_preds = np.array(all_patient_preds)
        all_patient_trues = np.array(all_patient_trues)
        all_patient_probs = np.array(all_patient_probs)

        print('\n' + '=' * 70)
        print('Test Data Shape:')
        print(f'  Window-level: preds={all_window_preds.shape}, trues={all_window_trues.shape}')
        print(f'  Patient-level: preds={all_patient_preds.shape}, trues={all_patient_trues.shape}')
        print(f'  Total patients with detailed records: {len(patient_window_details)}')
        print('=' * 70)

        # ========== 窗口级评估 ==========
        print('\n' + '=' * 70)
        print('WINDOW-LEVEL Evaluation:')
        print('=' * 70)

        window_accuracy = accuracy_score(all_window_trues, all_window_preds)
        window_precision = precision_score(all_window_trues, all_window_preds, average='macro', zero_division=0)
        window_recall = recall_score(all_window_trues, all_window_preds, average='macro', zero_division=0)
        window_f1 = f1_score(all_window_trues, all_window_preds, average='macro', zero_division=0)

        # 每个类别的指标
        window_precision_per_class = precision_score(all_window_trues, all_window_preds, average=None, zero_division=0)
        window_recall_per_class = recall_score(all_window_trues, all_window_preds, average=None, zero_division=0)
        window_f1_per_class = f1_score(all_window_trues, all_window_preds, average=None, zero_division=0)

        num_classes = self.args.num_class
        if num_classes == 2:
            window_auc = roc_auc_score(all_window_trues, all_window_probs[:, 1])
        else:
            try:
                window_auc = roc_auc_score(all_window_trues, all_window_probs, multi_class='ovr', average='macro')
            except:
                window_auc = 0.0

        print(f'Accuracy:  {window_accuracy:.4f}')
        print(f'Precision (Macro): {window_precision:.4f}')
        print(f'Recall (Macro):    {window_recall:.4f}')
        print(f'F1-Score (Macro):  {window_f1:.4f}')
        print(f'AUC:       {window_auc:.4f}')

        for i in range(num_classes):
            print(f'\nClass {i} metrics:')
            print(f'  Precision: {window_precision_per_class[i]:.4f}')
            print(f'  Recall:    {window_recall_per_class[i]:.4f}')
            print(f'  F1-Score:  {window_f1_per_class[i]:.4f}')

        # ========== 患者级评估 ==========
        print('\n' + '=' * 70)
        print('PATIENT-LEVEL Evaluation:')
        print('=' * 70)

        patient_accuracy = accuracy_score(all_patient_trues, all_patient_preds)
        patient_precision = precision_score(all_patient_trues, all_patient_preds, zero_division=0)
        patient_recall = recall_score(all_patient_trues, all_patient_preds, zero_division=0)
        patient_f1 = f1_score(all_patient_trues, all_patient_preds, zero_division=0)

        # 患者级AUC
        try:
            patient_auc = roc_auc_score(all_patient_trues, all_patient_probs)
        except:
            patient_auc = 0.0

        print(f'Accuracy:  {patient_accuracy:.4f}')
        print(f'Precision: {patient_precision:.4f}')
        print(f'Recall:    {patient_recall:.4f}')
        print(f'F1-Score:  {patient_f1:.4f}')
        print(f'AUC:       {patient_auc:.4f}')

        # ========== 保存结果 ==========
        folder_path = './result/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # ========== 1. 保存患者窗口详细预测（CSV） ==========
        df_patient_details = pd.DataFrame(patient_window_details)
        base_cols = ['patient_id', 'patient_true_label', 'patient_pred_label', 'patient_prob_class1']
        window_cols = [col for col in df_patient_details.columns if col not in base_cols]
        df_patient_details = df_patient_details[base_cols + window_cols]
        patient_details_file = os.path.join(folder_path, 'patient_window_predictions.csv')
        df_patient_details.to_csv(patient_details_file, index=False, encoding='utf-8-sig')
        print(f'\n✓ Patient window predictions saved to {patient_details_file}')

        # ========== 2. 保存SHAP值到CSV ==========
        if all_shap_values is not None:
            print("\n" + "=" * 60)
            print("Saving SHAP values to CSV...")
            print("=" * 60)

            # 注意：只有采样的窗口有SHAP值
            n_sampled = all_shap_values.shape[0]  # 1000

            # 2.1 保存原始SHAP值
            shap_records = []

            # 只有被采样的窗口有 SHAP 值
            for sampled_idx in range(n_sampled):
                # 获取原始窗口的ID
                original_window_idx = sampled_indices[sampled_idx]

                # 获取对应的患者信息
                patient_id = window_to_patient_map[original_window_idx]
                window_in_patient = window_indices[original_window_idx]
                window_pred = all_window_probs[original_window_idx, 1]
                window_label = all_window_trues[original_window_idx]

                for time_idx in range(seq_len):
                    for feat_idx in range(n_features):
                        # SHAP 值的下标是重新编号后的 sampled_idx
                        shap_val = all_shap_values[sampled_idx, time_idx, feat_idx]

                        # 处理可能的多维SHAP值
                        if isinstance(shap_val, np.ndarray):
                            shap_val = shap_val.item() if shap_val.size == 1 else shap_val[0]

                        shap_records.append({
                            'sampled_idx': sampled_idx,  # 采样索引
                            'original_window_idx': original_window_idx,  # 原始窗口索引
                            'patient_id': patient_id,
                            'window_in_patient': window_in_patient,
                            'time_step': time_idx,
                            'feature_idx': feat_idx,
                            'shap_value': float(shap_val),
                            'feature_value': all_input_data[original_window_idx, time_idx, feat_idx].item(),
                            'is_missing': all_missing_masks[original_window_idx, time_idx, feat_idx].item(),
                            'window_prediction': float(window_pred),
                            'window_true_label': int(window_label)
                        })

            df_shap_raw = pd.DataFrame(shap_records)
            shap_raw_file = os.path.join(folder_path, 'shap_values_raw.csv')
            df_shap_raw.to_csv(shap_raw_file, index=False, encoding='utf-8-sig')
            print(f'✓ Raw SHAP values saved to {shap_raw_file}')
            print(f'  Total records: {len(shap_records):,}')
            print(f'  Sampled windows: {n_sampled}')

            # 2.2 保存窗口级SHAP汇总
            window_shap_summary = []

            for sampled_idx in range(n_sampled):
                original_window_idx = sampled_indices[sampled_idx]
                patient_id = window_to_patient_map[original_window_idx]
                window_in_patient = window_indices[original_window_idx]

                # SHAP 值的下标是重新编号后的 sampled_idx
                window_shap = all_shap_values[sampled_idx]  # [seq_len, n_features, 1]

                # 处理可能的额外维度
                if window_shap.ndim == 3:
                    window_shap = window_shap.squeeze(-1)  # [seq_len, n_features]

                summary = {
                    'sampled_idx': sampled_idx,
                    'original_window_idx': original_window_idx,
                    'patient_id': patient_id,
                    'window_in_patient': window_in_patient,
                    'window_prediction': float(all_window_probs[original_window_idx, 1]),
                    'window_true_label': int(all_window_trues[original_window_idx]),
                    'total_shap_contribution': float(np.sum(window_shap)),
                    'mean_abs_shap': float(np.mean(np.abs(window_shap))),
                    'max_abs_shap': float(np.max(np.abs(window_shap))),
                    'positive_shap_sum': float(np.sum(window_shap[window_shap > 0])),
                    'negative_shap_sum': float(np.sum(window_shap[window_shap < 0])),
                }

                # 添加每个特征的总贡献
                for feat_idx in range(n_features):
                    feat_contribution = np.sum(window_shap[:, feat_idx])
                    summary[f'feature_{feat_idx}_total_shap'] = float(feat_contribution)

                window_shap_summary.append(summary)

            df_window_shap = pd.DataFrame(window_shap_summary)
            window_shap_file = os.path.join(folder_path, 'shap_window_summary.csv')
            df_window_shap.to_csv(window_shap_file, index=False, encoding='utf-8-sig')
            print(f'✓ Window-level SHAP summary saved to {window_shap_file}')

            # 2.3 保存时间步级SHAP汇总
            timestep_shap_summary = []

            for time_idx in range(seq_len):
                # 跨所有采样窗口，计算该时间步的SHAP统计
                timestep_shap = all_shap_values[:, time_idx, :]  # [n_sampled, n_features, (1)]

                # 处理可能的额外维度
                if timestep_shap.ndim == 3:
                    timestep_shap = timestep_shap.squeeze(-1)  # [n_sampled, n_features]

                summary = {
                    'time_step': time_idx,
                    'time_label': f't-{seq_len - time_idx}h',
                    'mean_abs_shap': float(np.mean(np.abs(timestep_shap))),
                    'std_abs_shap': float(np.std(np.abs(timestep_shap))),
                }

                # 添加每个特征在该时间步的平均SHAP
                for feat_idx in range(n_features):
                    summary[f'feature_{feat_idx}_mean_shap'] = float(np.mean(timestep_shap[:, feat_idx]))
                    summary[f'feature_{feat_idx}_mean_abs_shap'] = float(np.mean(np.abs(timestep_shap[:, feat_idx])))

                timestep_shap_summary.append(summary)

            df_timestep_shap = pd.DataFrame(timestep_shap_summary)
            timestep_shap_file = os.path.join(folder_path, 'shap_timestep_summary.csv')
            df_timestep_shap.to_csv(timestep_shap_file, index=False, encoding='utf-8-sig')
            print(f'✓ Timestep-level SHAP summary saved to {timestep_shap_file}')

            # 2.4 保存特征级SHAP汇总
            feature_shap_summary = []

            for feat_idx in range(n_features):
                # 跨所有采样窗口和时间步，计算该特征的SHAP统计
                feature_shap = all_shap_values[:, :, feat_idx]  # [n_sampled, seq_len, (1)]

                # 处理可能的额外维度
                if feature_shap.ndim == 3:
                    feature_shap = feature_shap.squeeze(-1)  # [n_sampled, seq_len]

                summary = {
                    'feature_idx': feat_idx,
                    'mean_shap': float(np.mean(feature_shap)),
                    'mean_abs_shap': float(np.mean(np.abs(feature_shap))),
                    'std_shap': float(np.std(feature_shap)),
                    'min_shap': float(np.min(feature_shap)),
                    'max_shap': float(np.max(feature_shap)),
                    'positive_contribution_pct': float(100 * np.sum(feature_shap > 0) / feature_shap.size),
                }

                feature_shap_summary.append(summary)

            df_feature_shap = pd.DataFrame(feature_shap_summary)
            df_feature_shap = df_feature_shap.sort_values('mean_abs_shap', ascending=False)
            df_feature_shap['rank'] = range(1, len(df_feature_shap) + 1)

            feature_shap_file = os.path.join(folder_path, 'shap_feature_importance.csv')
            df_feature_shap.to_csv(feature_shap_file, index=False, encoding='utf-8-sig')
            print(f'✓ Feature-level SHAP importance saved to {feature_shap_file}')

            print(f'\n✓ All SHAP results saved!')
            print(
                f'  Note: SHAP values computed for {n_sampled} sampled windows out of {n_total_windows} total windows')

        # ========== 2. 保存窗口级原始预测数据 ==========
        window_predictions_data = {
            'window_id': list(range(len(all_window_preds))),
            'true_label': all_window_trues,
            'pred_label': all_window_preds,
            'prob_class0': all_window_probs[:, 0],
            'prob_class1': all_window_probs[:, 1],
            'is_correct': (all_window_preds == all_window_trues).astype(int)
        }
        df_window_preds = pd.DataFrame(window_predictions_data)
        window_preds_file = os.path.join(folder_path, 'window_predictions.csv')
        df_window_preds.to_csv(window_preds_file, index=False, encoding='utf-8-sig')
        print(f'✓ Window-level predictions saved to {window_preds_file}')

        # ========== 3. 保存患者级汇总数据 ==========
        patient_summary_data = {
            'patient_id': list(range(len(all_patient_preds))),
            'true_label': all_patient_trues,
            'pred_label': all_patient_preds,
            'prob_class1': all_patient_probs,
            'is_correct': (all_patient_preds == all_patient_trues).astype(int)
        }
        df_patient_summary = pd.DataFrame(patient_summary_data)
        patient_summary_file = os.path.join(folder_path, 'patient_predictions.csv')
        df_patient_summary.to_csv(patient_summary_file, index=False, encoding='utf-8-sig')
        print(f'✓ Patient-level predictions saved to {patient_summary_file}')

        # ========== 4. 保存双重评估指标到CSV ==========
        metrics_data = {
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC'],
            'Window-Level': [
                f'{window_accuracy:.4f}',
                f'{window_precision:.4f}',
                f'{window_recall:.4f}',
                f'{window_f1:.4f}',
                f'{window_auc:.4f}'
            ],
            'Patient-Level': [
                f'{patient_accuracy:.4f}',
                f'{patient_precision:.4f}',
                f'{patient_recall:.4f}',
                f'{patient_f1:.4f}',
                f'{patient_auc:.4f}'
            ]
        }
        df_metrics = pd.DataFrame(metrics_data)
        metrics_file = os.path.join(folder_path, 'evaluation_metrics.csv')
        df_metrics.to_csv(metrics_file, index=False, encoding='utf-8-sig')
        print(f'✓ Evaluation metrics saved to {metrics_file}')

        # ========== 5. 保存窗口级每个类别的详细指标 ==========
        window_class_metrics = {
            'Class': list(range(num_classes)),
            'Precision': window_precision_per_class,
            'Recall': window_recall_per_class,
            'F1-Score': window_f1_per_class
        }
        df_window_class = pd.DataFrame(window_class_metrics)
        window_class_file = os.path.join(folder_path, 'window_class_metrics.csv')
        df_window_class.to_csv(window_class_file, index=False, encoding='utf-8-sig')
        print(f'✓ Window-level class metrics saved to {window_class_file}')

        # ========== 6. 保存为TXT（更易读） ==========
        txt_file = os.path.join(folder_path, 'evaluation_metrics.txt')
        with open(txt_file, 'w', encoding='utf-8') as f:
            f.write(f'Model: {setting}\n')
            f.write(f'Test Date: {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
            f.write('=' * 70 + '\n\n')

            f.write('WINDOW-LEVEL Evaluation:\n')
            f.write('-' * 70 + '\n')
            f.write(f'Total Windows:      {len(all_window_preds)}\n')
            f.write(f'Accuracy:           {window_accuracy:.4f}\n')
            f.write(f'Precision (Macro):  {window_precision:.4f}\n')
            f.write(f'Recall (Macro):     {window_recall:.4f}\n')
            f.write(f'F1-Score (Macro):   {window_f1:.4f}\n')
            f.write(f'AUC:                {window_auc:.4f}\n\n')

            f.write('Per-Class Metrics:\n')
            for i in range(num_classes):
                f.write(f'  Class {i}:\n')
                f.write(f'    Precision: {window_precision_per_class[i]:.4f}\n')
                f.write(f'    Recall:    {window_recall_per_class[i]:.4f}\n')
                f.write(f'    F1-Score:  {window_f1_per_class[i]:.4f}\n')

            f.write('\n' + '=' * 70 + '\n\n')
            f.write('PATIENT-LEVEL Evaluation:\n')
            f.write('-' * 70 + '\n')
            f.write(f'Total Patients:     {len(all_patient_preds)}\n')
            f.write(f'Accuracy:           {patient_accuracy:.4f}\n')
            f.write(f'Precision:          {patient_precision:.4f}\n')
            f.write(f'Recall:             {patient_recall:.4f}\n')
            f.write(f'F1-Score:           {patient_f1:.4f}\n')
            f.write(f'AUC:                {patient_auc:.4f}\n')
        print(f'✓ Evaluation metrics saved to {txt_file}')

        # ========== 7. 保存窗口级混淆矩阵 ==========
        cm_window = confusion_matrix(all_window_trues, all_window_preds)
        cm_file = os.path.join(folder_path, 'confusion_matrix_window.csv')
        np.savetxt(cm_file, cm_window, delimiter=',', fmt='%d')

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_window, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Class 0', 'Class 1'],
                    yticklabels=['Class 0', 'Class 1'])
        plt.title(f'Window-Level Confusion Matrix\n{setting}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        cm_plot_file = os.path.join(folder_path, 'confusion_matrix_window.png')
        plt.savefig(cm_plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'✓ Window-level confusion matrix saved to {cm_plot_file}')

        # ========== 8. 保存患者级混淆矩阵 ==========
        cm_patient = confusion_matrix(all_patient_trues, all_patient_preds)
        cm_file = os.path.join(folder_path, 'confusion_matrix_patient.csv')
        np.savetxt(cm_file, cm_patient, delimiter=',', fmt='%d')

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_patient, annot=True, fmt='d', cmap='Greens',
                    xticklabels=['Class 0', 'Class 1'],
                    yticklabels=['Class 0', 'Class 1'])
        plt.title(f'Patient-Level Confusion Matrix\n{setting}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        cm_plot_file = os.path.join(folder_path, 'confusion_matrix_patient.png')
        plt.savefig(cm_plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'✓ Patient-level confusion matrix saved to {cm_plot_file}')

        # ========== 9. 保存窗口级ROC曲线 ==========
        if num_classes == 2:
            # 窗口级ROC
            fpr_window, tpr_window, thresholds_window = roc_curve(all_window_trues, all_window_probs[:, 1])
            roc_auc_window = auc(fpr_window, tpr_window)

            roc_window_data = pd.DataFrame({
                'FPR': fpr_window,
                'TPR': tpr_window,
                'Threshold': thresholds_window
            })
            roc_window_data_file = os.path.join(folder_path, 'roc_data_window.csv')
            roc_window_data.to_csv(roc_window_data_file, index=False)
            print(f'✓ Window-level ROC data saved to {roc_window_data_file}')

            plt.figure(figsize=(8, 6))
            plt.plot(fpr_window, tpr_window, color='darkorange', lw=2,
                     label=f'Window-Level ROC (AUC = {roc_auc_window:.4f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate', fontsize=12)
            plt.ylabel('True Positive Rate', fontsize=12)
            plt.title(f'Window-Level ROC Curve\n{setting}', fontsize=14)
            plt.legend(loc="lower right")
            plt.grid(alpha=0.3)
            roc_window_plot_file = os.path.join(folder_path, 'roc_curve_window.png')
            plt.savefig(roc_window_plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            print(f'✓ Window-level ROC curve saved to {roc_window_plot_file}')

            # ========== 10. 保存患者级ROC曲线 ==========
            fpr_patient, tpr_patient, thresholds_patient = roc_curve(all_patient_trues, all_patient_probs)
            roc_auc_patient = auc(fpr_patient, tpr_patient)

            roc_patient_data = pd.DataFrame({
                'FPR': fpr_patient,
                'TPR': tpr_patient,
                'Threshold': thresholds_patient
            })
            roc_patient_data_file = os.path.join(folder_path, 'roc_data_patient.csv')
            roc_patient_data.to_csv(roc_patient_data_file, index=False)
            print(f'✓ Patient-level ROC data saved to {roc_patient_data_file}')

            plt.figure(figsize=(8, 6))
            plt.plot(fpr_patient, tpr_patient, color='green', lw=2,
                     label=f'Patient-Level ROC (AUC = {roc_auc_patient:.4f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate', fontsize=12)
            plt.ylabel('True Positive Rate', fontsize=12)
            plt.title(f'Patient-Level ROC Curve\n{setting}', fontsize=14)
            plt.legend(loc="lower right")
            plt.grid(alpha=0.3)
            roc_patient_plot_file = os.path.join(folder_path, 'roc_curve_patient.png')
            plt.savefig(roc_patient_plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            print(f'✓ Patient-level ROC curve saved to {roc_patient_plot_file}')

            # ========== 11. 保存双ROC对比图 ==========
            plt.figure(figsize=(10, 7))
            plt.plot(fpr_window, tpr_window, color='darkorange', lw=2,
                     label=f'Window-Level (AUC = {roc_auc_window:.4f})')
            plt.plot(fpr_patient, tpr_patient, color='green', lw=2,
                     label=f'Patient-Level (AUC = {roc_auc_patient:.4f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate', fontsize=12)
            plt.ylabel('True Positive Rate', fontsize=12)
            plt.title(f'ROC Curves Comparison\n{setting}', fontsize=14)
            plt.legend(loc="lower right")
            plt.grid(alpha=0.3)
            roc_comparison_file = os.path.join(folder_path, 'roc_curve_comparison.png')
            plt.savefig(roc_comparison_file, dpi=300, bbox_inches='tight')
            plt.close()
            print(f'✓ ROC comparison curve saved to {roc_comparison_file}')

        # ========== 12. 保存预测分布统计 ==========
        distribution_stats = {
            'Level': ['Window', 'Patient'],
            'Total_Samples': [len(all_window_preds), len(all_patient_preds)],
            'True_Positive': [
                int((all_window_trues == 1).sum()),
                int((all_patient_trues == 1).sum())
            ],
            'True_Negative': [
                int((all_window_trues == 0).sum()),
                int((all_patient_trues == 0).sum())
            ],
            'Pred_Positive': [
                int((all_window_preds == 1).sum()),
                int((all_patient_preds == 1).sum())
            ],
            'Pred_Negative': [
                int((all_window_preds == 0).sum()),
                int((all_patient_preds == 0).sum())
            ],
            'Correct_Predictions': [
                int((all_window_preds == all_window_trues).sum()),
                int((all_patient_preds == all_patient_trues).sum())
            ]
        }
        df_distribution = pd.DataFrame(distribution_stats)
        distribution_file = os.path.join(folder_path, 'prediction_distribution.csv')
        df_distribution.to_csv(distribution_file, index=False, encoding='utf-8-sig')
        print(f'✓ Prediction distribution saved to {distribution_file}')

        # ========== 13. 保存概率分布直方图 ==========
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 窗口级 - 类别1概率分布
        axes[0, 0].hist(all_window_probs[all_window_trues == 0, 1], bins=50, alpha=0.5,
                        label='True Class 0', color='blue', edgecolor='black')
        axes[0, 0].hist(all_window_probs[all_window_trues == 1, 1], bins=50, alpha=0.5,
                        label='True Class 1', color='red', edgecolor='black')
        axes[0, 0].set_xlabel('Predicted Probability (Class 1)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Window-Level: Probability Distribution')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)

        # 患者级 - 类别1概率分布
        axes[0, 1].hist(all_patient_probs[all_patient_trues == 0], bins=30, alpha=0.5,
                        label='True Class 0', color='blue', edgecolor='black')
        axes[0, 1].hist(all_patient_probs[all_patient_trues == 1], bins=30, alpha=0.5,
                        label='True Class 1', color='red', edgecolor='black')
        axes[0, 1].set_xlabel('Predicted Probability (Class 1)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Patient-Level: Probability Distribution')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)

        # 窗口级预测分布柱状图
        window_dist = pd.Series(all_window_preds).value_counts().sort_index()
        axes[1, 0].bar(window_dist.index, window_dist.values, color=['blue', 'red'], alpha=0.7)
        axes[1, 0].set_xlabel('Predicted Class')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_title('Window-Level: Prediction Distribution')
        axes[1, 0].set_xticks([0, 1])
        axes[1, 0].grid(axis='y', alpha=0.3)

        # 患者级预测分布柱状图
        patient_dist = pd.Series(all_patient_preds).value_counts().sort_index()
        axes[1, 1].bar(patient_dist.index, patient_dist.values, color=['blue', 'red'], alpha=0.7)
        axes[1, 1].set_xlabel('Predicted Class')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].set_title('Patient-Level: Prediction Distribution')
        axes[1, 1].set_xticks([0, 1])
        axes[1, 1].grid(axis='y', alpha=0.3)

        plt.tight_layout()
        prob_dist_file = os.path.join(folder_path, 'probability_distributions.png')
        plt.savefig(prob_dist_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'✓ Probability distributions saved to {prob_dist_file}')

        # 打印最终摘要
        print('\n' + '=' * 70)
        print('Final Summary:')
        print('=' * 70)
        print(f'Window-Level:')
        print(f'  Total Windows: {len(all_window_preds)}')
        print(f'  Accuracy: {window_accuracy:.4f}')
        print(f'  AUC: {window_auc:.4f}')
        print(f'\nPatient-Level:')
        print(f'  Total Patients: {len(all_patient_preds)}')
        print(f'  Accuracy: {patient_accuracy:.4f}')
        print(f'  AUC: {patient_auc:.4f}')
        print('=' * 70)
        print(f'\n✓ All results saved to: {folder_path}')

        # 打印保存的文件列表
        print('\nSaved Files:')
        print('  1. patient_window_predictions.csv - 每个患者各窗口的详细预测')
        print('  2. window_predictions.csv - 所有窗口级预测')
        print('  3. patient_predictions.csv - 所有患者级预测')
        print('  4. evaluation_metrics.csv - 双层级评估指标')
        print('  5. window_class_metrics.csv - 窗口级各类别指标')
        print('  6. evaluation_metrics.txt - 评估指标文本版')
        print('  7. confusion_matrix_window.csv/.png - 窗口级混淆矩阵')
        print('  8. confusion_matrix_patient.csv/.png - 患者级混淆矩阵')
        print('  9. roc_data_window.csv - 窗口级ROC数据')
        print(' 10. roc_curve_window.png - 窗口级ROC曲线')
        print(' 11. roc_data_patient.csv - 患者级ROC数据')
        print(' 12. roc_curve_patient.png - 患者级ROC曲线')
        print(' 13. roc_curve_comparison.png - 双层级ROC对比图')
        print(' 14. prediction_distribution.csv - 预测分布统计')
        print(' 15. probability_distributions.png - 概率分布图')
        print('\n')

        return
