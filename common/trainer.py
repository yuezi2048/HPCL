# coding: utf-8
# @email: enoche.chow@gmail.com

r"""
################################
"""

import os
import itertools
import torch
import torch.optim as optim
from torch.nn.utils.clip_grad import clip_grad_norm_
import numpy as np
import matplotlib.pyplot as plt

from time import time
from logging import getLogger

from utils.utils import get_local_time, early_stopping, dict2str
from utils.topk_evaluator import TopKEvaluator

# 添加以下导入用于 t-SNE 可视化
import seaborn as sns
from sklearn.manifold import TSNE

import torch.nn.functional as F


class AbstractTrainer(object):
    r"""Trainer Class is used to manage the training and evaluation processes of recommender system models.
    AbstractTrainer is an abstract class in which the fit() and evaluate() method should be implemented according
    to different training and evaluation strategies.
    """

    def __init__(self, config, model):
        self.config = config
        self.model = model

    def fit(self, train_data):
        r"""Train the model based on the train data.

        """
        raise NotImplementedError('Method [next] should be implemented.')

    def evaluate(self, eval_data):
        r"""Evaluate the model based on the eval data.

        """

        raise NotImplementedError('Method [next] should be implemented.')


class Trainer(AbstractTrainer):
    r"""The basic Trainer for basic training and evaluation strategies in recommender systems. This class defines common
    functions for training and evaluation processes of most recommender system models, including fit(), evaluate(),
   and some other features helpful for model training and evaluation.

    Generally speaking, this class can serve most recommender system models, If the training process of the model is to
    simply optimize a single loss without involving any complex training strategies, such as adversarial learning,
    pre-training and so on.

    Initializing the Trainer needs two parameters: `config` and `model`. `config` records the parameters information
    for controlling training and evaluation, such as `learning_rate`, `epochs`, `eval_step` and so on.
    More information can be found in [placeholder]. `model` is the instantiated object of a Model Class.

    """

    def __init__(self, config, model, mg=False):
        super(Trainer, self).__init__(config, model)

        self.logger = getLogger()
        self.learner = config['learner']
        self.learning_rate = config['learning_rate']
        self.epochs = config['epochs']
        self.eval_step = min(config['eval_step'], self.epochs)
        self.stopping_step = config['stopping_step']
        self.clip_grad_norm = config['clip_grad_norm']
        self.valid_metric = config['valid_metric'].lower()
        self.valid_metric_bigger = config['valid_metric_bigger']
        self.test_batch_size = config['eval_batch_size']
        self.device = config['device']
        self.weight_decay = 0.0
        if config['weight_decay'] is not None:
            wd = config['weight_decay']
            self.weight_decay = eval(wd) if isinstance(wd, str) else wd

        self.req_training = config['req_training']

        # t-SNE 可视化相关配置
        self.tsne_enabled = config['tsne_enabled']
        self.tsne_interval = config['tsne_interval']  # 每隔多少个epoch生成一次t-SNE图
        self.tsne_sample_size = config['tsne_sample_size']  # 采样物品数量
        self.tsne_perplexity = config['tsne_perplexity']  # t-SNE的perplexity参数

        self.start_epoch = 0
        self.cur_step = 0

        tmp_dd = {}
        for j, k in list(itertools.product(config['metrics'], config['topk'])):
            tmp_dd[f'{j.lower()}@{k}'] = 0.0
        self.best_valid_score = -1
        self.best_valid_result = tmp_dd
        self.best_test_upon_valid = tmp_dd
        self.train_loss_dict = dict()
        self.optimizer = self._build_optimizer()

        #fac = lambda epoch: 0.96 ** (epoch / 50)
        # lr_scheduler = config['learning_rate_scheduler']        # check zero?
        # fac = lambda epoch: lr_scheduler[0] ** (epoch / lr_scheduler[1])
        # scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=fac)
        # self.lr_scheduler = scheduler

        # --- 稳健提升二：引入余弦退火学习率 ---
        # T_max 设置为总 epoch 数，eta_min 为学习率衰减的下限
        self.lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.epochs,
            eta_min=1e-6
        )
        # --------------------------------------

        self.eval_type = config['eval_type']
        self.evaluator = TopKEvaluator(config)

        self.item_tensor = None
        self.tot_item_num = None
        self.mg = mg
        self.alpha1 = config['alpha1']
        self.alpha2 = config['alpha2']
        self.beta = config['beta']

    def _build_optimizer(self):
        r"""Init the Optimizer

        Returns:
            torch.optim: the optimizer
        """
        if self.learner.lower() == 'adam':
            optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        elif self.learner.lower() == 'sgd':
            optimizer = optim.SGD(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        elif self.learner.lower() == 'adagrad':
            optimizer = optim.Adagrad(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        elif self.learner.lower() == 'rmsprop':
            optimizer = optim.RMSprop(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        else:
            self.logger.warning('Received unrecognized optimizer, set default Adam optimizer')
            optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        return optimizer

    def _train_epoch(self, train_data, epoch_idx, loss_func=None):
        r"""Train the model in an epoch

        Args:
            train_data (DataLoader): The train data.
            epoch_idx (int): The current epoch id.
            loss_func (function): The loss function of :attr:`model`. If it is ``None``, the loss function will be
                :attr:`self.model.calculate_loss`. Defaults to ``None``.

        Returns:
            float/tuple: The sum of loss returned by all batches in this epoch. If the loss in each batch contains
            multiple parts and the model return these multiple parts loss instead of the sum of loss, It will return a
            tuple which includes the sum of loss in each part.
        """
        if not self.req_training:
            return 0.0, []
        self.model.train()
        loss_func = loss_func or self.model.calculate_loss
        total_loss = None
        loss_batches = []
        for batch_idx, interaction in enumerate(train_data):
            self.optimizer.zero_grad()
            second_inter = interaction.clone()
            losses = loss_func(interaction)
            
            if isinstance(losses, tuple):
                loss = sum(losses)
                loss_tuple = tuple(per_loss.item() for per_loss in losses)
                total_loss = loss_tuple if total_loss is None else tuple(map(sum, zip(total_loss, loss_tuple)))
            else:
                loss = losses
                total_loss = losses.item() if total_loss is None else total_loss + losses.item()
            if self._check_nan(loss):
                self.logger.info('Loss is nan at epoch: {}, batch index: {}. Exiting.'.format(epoch_idx, batch_idx))
                return loss, torch.tensor(0.0)
            
            if self.mg and batch_idx % self.beta == 0:
                first_loss = self.alpha1 * loss
                first_loss.backward()

                self.optimizer.step()
                self.optimizer.zero_grad()
                
                losses = loss_func(second_inter)
                if isinstance(losses, tuple):
                    loss = sum(losses)
                else:
                    loss = losses
                    
                if self._check_nan(loss):
                    self.logger.info('Loss is nan at epoch: {}, batch index: {}. Exiting.'.format(epoch_idx, batch_idx))
                    return loss, torch.tensor(0.0)
                second_loss = -1 * self.alpha2 * loss
                second_loss.backward()
            else:
                loss.backward()
                
            if self.clip_grad_norm:
                clip_grad_norm_(self.model.parameters(), **self.clip_grad_norm)
            self.optimizer.step()
            loss_batches.append(loss.detach())
            # for test
            #if batch_idx == 0:
            #    break
        return total_loss, loss_batches

    def _valid_epoch(self, valid_data):
        r"""Valid the model with valid data

        Args:
            valid_data (DataLoader): the valid data

        Returns:
            float: valid score
            dict: valid result
        """
        valid_result = self.evaluate(valid_data)
        valid_score = valid_result[self.valid_metric] if self.valid_metric else valid_result['NDCG@20']
        return valid_score, valid_result

    def _check_nan(self, loss):
        if torch.isnan(loss):
            #raise ValueError('Training loss is nan')
            return True

    def _generate_train_loss_output(self, epoch_idx, s_time, e_time, losses):
        train_loss_output = 'epoch %d training [time: %.2fs, ' % (epoch_idx, e_time - s_time)
        if isinstance(losses, tuple):
            train_loss_output = ', '.join('train_loss%d: %.4f' % (idx + 1, loss) for idx, loss in enumerate(losses))
        else:
            train_loss_output += 'train loss: %.4f' % losses
        return train_loss_output + ']'

    def fit(self, train_data, valid_data=None, test_data=None, saved=False, verbose=True):
        r"""Train the model based on the train data and the valid data.

        Args:
            train_data (DataLoader): the train data
            valid_data (DataLoader, optional): the valid data, default: None.
                                               If it's None, the early_stopping is invalid.
            test_data (DataLoader, optional): None
            verbose (bool, optional): whether to write training and evaluation information to logger, default: True
            saved (bool, optional): whether to save the model parameters, default: True

        Returns:
             (float, dict): best valid score and best valid result. If valid_data is None, it returns (-1, None)
        """
        # --- 新增: 定义模型保存路径和文件名 ---
        if saved:
            # 创建保存目录 (如果不存在)
            saved_dir = os.path.join(self.config['checkpoint_dir'], self.config['model'])
            os.makedirs(saved_dir, exist_ok=True)

            # 生成一个包含时间戳的唯一文件名
            file_name = f"{self.config['model']}-{self.config['dataset']}-{get_local_time()}.pth"
            saved_model_file = os.path.join(saved_dir, file_name)
        # --- 新增结束 ---

        for epoch_idx in range(self.start_epoch, self.epochs):
            # train
            training_start_time = time()
            self.model.pre_epoch_processing()
            train_loss, _ = self._train_epoch(train_data, epoch_idx)
            if torch.is_tensor(train_loss):
                # get nan loss
                break
            #for param_group in self.optimizer.param_groups:
            #    print('======lr: ', param_group['lr'])
            self.lr_scheduler.step()

            self.train_loss_dict[epoch_idx] = sum(train_loss) if isinstance(train_loss, tuple) else train_loss
            training_end_time = time()
            train_loss_output = \
                self._generate_train_loss_output(epoch_idx, training_start_time, training_end_time, train_loss)
            post_info = self.model.post_epoch_processing()
            if verbose:
                self.logger.info(train_loss_output)
                if post_info is not None:
                    self.logger.info(post_info)

            # --- 新增: 生成 t-SNE 可视化 ---
            self._generate_tsne_visualization(epoch_idx)
            # --- 新增结束 ---

            # eval: To ensure the test result is the best model under validation data, set self.eval_step == 1
            if (epoch_idx + 1) % self.eval_step == 0:
                valid_start_time = time()
                valid_score, valid_result = self._valid_epoch(valid_data)
                self.best_valid_score, self.cur_step, stop_flag, update_flag = early_stopping(
                    valid_score, self.best_valid_score, self.cur_step,
                    max_step=self.stopping_step, bigger=self.valid_metric_bigger)
                valid_end_time = time()
                valid_score_output = "epoch %d evaluating [time: %.2fs, valid_score: %f]" % \
                                     (epoch_idx, valid_end_time - valid_start_time, valid_score)
                valid_result_output = 'valid result: \n' + dict2str(valid_result)
                # test
                _, test_result = self._valid_epoch(test_data)
                if verbose:
                    self.logger.info(valid_score_output)
                    self.logger.info(valid_result_output)
                    self.logger.info('test result: \n' + dict2str(test_result))
                if update_flag:
                    update_output = '██ ' + self.config['model'] + '--Best validation results updated!!!'
                    if verbose:
                        self.logger.info(update_output)
                    self.best_valid_result = valid_result
                    self.best_test_upon_valid = test_result

                    # --- 新增: 在这里执行模型保存 ---
                    if saved:
                        torch.save(self.model.state_dict(), saved_model_file)
                        self.logger.info(f"██ Best model saved to: {saved_model_file}")
                    # --- 新增结束 ---

                if stop_flag:
                    stop_output = '+++++Finished training, best eval result in epoch %d' % \
                                  (epoch_idx - self.cur_step * self.eval_step)
                    if verbose:
                        self.logger.info(stop_output)
                    break
        return self.best_valid_score, self.best_valid_result, self.best_test_upon_valid


    @torch.no_grad()
    def evaluate(self, eval_data, is_test=False, idx=0):
        r"""Evaluate the model based on the eval data.
        Returns:
            dict: eval result, key is the eval metric and value in the corresponding metric value
        """
        self.model.eval()

        # batch full users
        batch_matrix_list = []
        for batch_idx, batched_data in enumerate(eval_data):
            # predict: interaction without item ids
            scores = self.model.full_sort_predict(batched_data)
            masked_items = batched_data[1]
            # mask out pos items
            scores[masked_items[0], masked_items[1]] = -1e10
            # rank and get top-k
            _, topk_index = torch.topk(scores, max(self.config['topk']), dim=-1)  # nusers x topk
            batch_matrix_list.append(topk_index)
        return self.evaluator.evaluate(batch_matrix_list, eval_data, is_test=is_test, idx=idx)

    def plot_train_loss(self, show=True, save_path=None):
        r"""Plot the train loss in each epoch

        Args:
            show (bool, optional): whether to show this figure, default: True
            save_path (str, optional): the data path to save the figure, default: None.
                                       If it's None, it will not be saved.
        """
        epochs = list(self.train_loss_dict.keys())
        epochs.sort()
        values = [float(self.train_loss_dict[epoch]) for epoch in epochs]
        plt.plot(epochs, values)
        plt.xticks(epochs)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        if show:
            plt.show()
        if save_path:
            plt.savefig(save_path)

    def _generate_tsne_visualization(self, epoch_idx):
        """
        基于模型训练后特征 (Specific Space) 与真实聚类标签的 t-SNE 与质量评估
        (已修复度量冲突、颜色复用、特征输入断层等学术画图Bug)
        """
        if not self.tsne_enabled or epoch_idx % self.tsne_interval != 0:
            return

        self.logger.info(f'Generating t-SNE visualization for Specific Space (Epoch {epoch_idx})...')

        try:
            self.model.eval()
            with torch.no_grad():
                if not hasattr(self.model, 'mge'):
                    return

                # ==========================================
                # 1. 提取真实的、包含梯度的特征输入 mge
                # ==========================================
                v_emb = getattr(self.model, 'image_embedding', None)
                t_emb = getattr(self.model, 'text_embedding', None)
                v_weight = v_emb.weight if v_emb is not None else None
                t_weight = t_emb.weight if t_emb is not None else None

                # 适配修改过签名的 mge 方法
                try:
                    _, _, item_image_s, item_text_s = self.model.mge(v_emb=v_weight, t_emb=t_weight)
                except TypeError:
                    # 如果 mge 还没改签名，走老逻辑兜底
                    _, _, item_image_s, item_text_s = self.model.mge()

                # 融合视觉和文本特征代表该物品的整体特有特征
                item_image_s = F.normalize(item_image_s, p=2, dim=-1)
                item_text_s = F.normalize(item_text_s, p=2, dim=-1)
                s_feat = (item_image_s + item_text_s) / 2.0
                s_feat = F.normalize(s_feat, p=2, dim=-1)  # 再次归一化以确保位于单位超球面上

                # ==========================================
                # 2. 获取真实标签并进行 Top-K 社区过滤 (避免颜色灾难)
                # ==========================================
                if not hasattr(self.model, 'item_community_map'):
                    self.logger.warning("No item_community_map found. Skip clustering evaluation.")
                    return

                all_labels = self.model.item_community_map.cpu().numpy()

                # 统计各个社区的大小，只取最大的 10 个社区进行可视化
                unique_labels, label_counts = np.unique(all_labels, return_counts=True)
                top_10_communities = unique_labels[np.argsort(-label_counts)][:10]

                # 过滤出只属于这 10 个核心社区的物品索引
                mask = np.isin(all_labels, top_10_communities)
                valid_indices = np.where(mask)[0]

                # ==========================================
                # 3. 采样并准备降维数据
                # ==========================================
                sample_size = min(self.tsne_sample_size, len(valid_indices))
                np.random.seed(42)
                indices = np.random.choice(valid_indices, sample_size, replace=False)

                sampled_embeddings = s_feat[indices].cpu().numpy()
                true_labels = all_labels[indices]

                # 将离散标签重新映射为 0~9，方便使用 tab10 调色板
                label_mapping = {label: idx for idx, label in enumerate(np.unique(true_labels))}
                mapped_labels = np.array([label_mapping[l] for l in true_labels])

                # ==========================================
                # 4. 计算科研级聚类指标 (强制使用 Cosine 距离)
                # ==========================================
                silhouette_score_val = 0.0
                calinski_harabasz_score_val = 0.0
                davies_bouldin_score_val = 0.0

                from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
                if len(np.unique(true_labels)) > 1:
                    # Silhouette 强制使用 cosine 距离，与对比学习的 InfoNCE 保持数学一致
                    silhouette_score_val = silhouette_score(sampled_embeddings, true_labels, metric='cosine')
                    calinski_harabasz_score_val = calinski_harabasz_score(sampled_embeddings, true_labels)
                    davies_bouldin_score_val = davies_bouldin_score(sampled_embeddings, true_labels)

                # ==========================================
                # 5. 执行 t-SNE 降维 (强制使用 Cosine 距离)
                # ==========================================
                # 注意：加入 metric='cosine' 极其重要！
                tsne = TSNE(n_components=2, perplexity=self.tsne_perplexity, init='pca', metric='cosine',
                            random_state=42)
                embeddings_2d = tsne.fit_transform(sampled_embeddings)

                # ==========================================
                # 6. 绘制图表：仅显示 Top-10 核心社区
                # ==========================================
                plt.figure(figsize=(10, 8))
                sns.set_style("white")

                # 使用 tab10 调色板，确保 10 个类别颜色高对比且不重复
                scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1],
                                      c=mapped_labels, cmap='tab10', alpha=0.8, s=60, edgecolors='w', linewidths=0.5)

                plt.title(f'Semantic Clustering in Specific Space (Epoch {epoch_idx})\n'
                          f'Silhouette: {silhouette_score_val:.4f} | CH: {calinski_harabasz_score_val:.1f} | DB: {davies_bouldin_score_val:.4f}',
                          fontsize=14, fontweight='bold')
                plt.xticks([])
                plt.yticks([])

                # 可选：添加图例
                # plt.legend(*scatter.legend_elements(), title="Communities", bbox_to_anchor=(1.05, 1), loc='upper left')

                plt.tight_layout()

                # ==========================================
                # 7. 保存图像
                # ==========================================
                save_dir = os.path.join(self.config['checkpoint_dir'], self.config['model'], 'tsne_clustering')
                os.makedirs(save_dir, exist_ok=True)
                filepath = os.path.join(save_dir, f"tsne_epoch_{epoch_idx}_sil_{silhouette_score_val:.4f}.png")

                plt.savefig(filepath, dpi=300, bbox_inches='tight')
                plt.close()

                self.logger.info(f't-SNE saved to {filepath}')
                self.logger.info(f'[Clustering] Silhouette Score: {silhouette_score_val:.4f} (Higher is better)')
                self.logger.info(f'[Clustering] Davies-Bouldin: {davies_bouldin_score_val:.4f} (Lower is better)')

        except Exception as e:
            self.logger.error(f"Error generating t-SNE visualization: {e}")