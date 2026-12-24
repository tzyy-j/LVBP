import torch
import torch.nn as nn
from torch.utils.data import DataLoader,Dataset
import numpy as np
import os,sys
import time
import json
import random
import logging
import argparse
import copy
root_dir =  os.path.dirname(os.path.abspath(__file__))
print(root_dir)

sys.path.append(root_dir)
sys.path.append(os.path.join(root_dir, 'preprocess'))
import models
from freq_views import get_experiment_config, list_configs, view_keys as freq_view_keys, LVBP_KERNELS

import tqdm
import torch.nn.functional as F
import pandas as pd
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using device:', device)
import scipy.signal as signal

def butter_bandpass(lowcut, highcut, fs, order=5):

    nyq = 0.5 * fs  # 奈奎斯特频率
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a

def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):

    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = signal.lfilter(b, a, data)
    return y

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed) # CPU
    torch.cuda.manual_seed(seed) # GPU
    torch.cuda.manual_seed_all(seed) # All GPU
    os.environ['PYTHONHASHSEED'] = str(seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False 

set_seed(2025)

def create_logger(logger_file_path):
    if not os.path.exists(logger_file_path):
        os.makedirs(logger_file_path)
    log_name = '{}.log'.format(time.strftime('%Y-%m-%d-%H-%M'))
    final_log_file = os.path.join(logger_file_path, log_name)

    logger = logging.getLogger() 
    logger.setLevel(logging.INFO) 

    file_handler = logging.FileHandler(final_log_file,encoding="utf-8") 
    console_handler = logging.StreamHandler() 


    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s: %(message)s "
    )

    file_handler.setFormatter(formatter)  
    console_handler.setFormatter(formatter) 
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


class Pair_dataset(Dataset):
    def __init__(self,eeg_data,blur_features,index_dict,view_levels=None,use_filter = False,low_freq = 0.1, high_freq = 50.0,select_period = [0,250]):
        super().__init__()

        self.blur_features = blur_features
        self.eeg_data = eeg_data
        self.index_dict = index_dict
        self.selected_period = select_period
        # MultiFreq keys: lf_1..lf_6, hf_1..hf_6 (feature dict keys without prefix)
        if view_levels is None:
            view_levels = ['lf_1','lf_2','lf_3','lf_4','lf_5','lf_6',
                           'hf_1','hf_2','hf_3','hf_4','hf_5','hf_6']
        self.view_levels = view_levels

        if use_filter:
            self.eeg_data = butter_bandpass_filter(self.eeg_data, low_freq, high_freq, fs=250, order=4)
            self.eeg_data = torch.from_numpy(self.eeg_data).float()


    def __len__(self):
        return len(self.eeg_data)
    
    def __getitem__(self, index):
            x       = self.eeg_data[index][:,self.selected_period[0]:self.selected_period[1]].float()
            x_key   = self.index_dict[index].replace('\\','/')

            sample  = {
                'eeg': x,
                'x_key':  x_key,
            }
            for level in self.view_levels:
                sample[level] = self.blur_features[level][x_key].float()

            return sample


class ClipPair_dataset(Dataset):
    """R13.1: EEG paired with frozen raw-image CLIP ViT-H features (no MultiFreq/D2/RN50)."""

    def __init__(self, eeg_data, clip_features, index_dict,
                 use_filter=False, low_freq=0.1, high_freq=50.0, select_period=None):
        super().__init__()
        if select_period is None:
            select_period = [0, 250]
        self.eeg_data = eeg_data
        self.clip_features = clip_features
        self.index_dict = index_dict
        self.selected_period = select_period
        if use_filter:
            self.eeg_data = butter_bandpass_filter(self.eeg_data, low_freq, high_freq, fs=250, order=4)
            self.eeg_data = torch.from_numpy(self.eeg_data).float()

    def __len__(self):
        return len(self.eeg_data)

    def __getitem__(self, index):
        x = self.eeg_data[index][:, self.selected_period[0]:self.selected_period[1]].float()
        x_key = str(self.index_dict[index]).replace('\\', '/')
        if x_key not in self.clip_features:
            raise KeyError('CLIP feature missing for image key: {}'.format(x_key))
        clip = self.clip_features[x_key]
        if not torch.is_tensor(clip):
            clip = torch.as_tensor(clip)
        return {
            'eeg': x,
            'x_key': x_key,
            'clip': clip.float(),
        }


def _load_clip_feature_dict(clip_feature_pt):
    blob = torch.load(clip_feature_pt, weights_only=False, map_location='cpu')
    # normalize keys; drop sidecar raw-norm entries if present
    out = {}
    for k, v in blob.items():
        ks = str(k).replace('\\', '/')
        if ks.endswith('::__raw_norm__'):
            continue
        if not torch.is_tensor(v):
            continue
        out[ks] = v.float()
    return out


def get_dataset(base_path,sub,cross_sub,select_channels = ['P7', 'P5', 'P3', 'P1','Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8','O1', 'Oz', 'O2'],use_filter = False,low_freq = 0.1, high_freq = 50.0,select_period = [0,250],view_levels=None,feature_tag='MultiFreq_lf6_hf6_orig_RN50',image_supervise='multifreq',clip_feature_pt=None):
    channels = ['Fp1', 'Fp2', 'AF7', 'AF3', 'AFz', 'AF4', 'AF8', 'F7', 'F5', 'F3',
                        'F1', 'F2', 'F4', 'F6', 'F8', 'FT9', 'FT7', 'FC5', 'FC3', 'FC1', 
                        'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10', 'T7', 'C5', 'C3', 'C1',
                        'Cz', 'C2', 'C4', 'C6', 'T8', 'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 
                        'CPz', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10', 'P7', 'P5', 'P3', 'P1',
                        'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8',
                        'O1', 'Oz', 'O2']
    selected_idx = [channels.index(ch) for ch in select_channels]

    use_clip = (image_supervise == 'clip')
    if use_clip:
        if not clip_feature_pt or not os.path.isfile(clip_feature_pt):
            raise FileNotFoundError(
                'image_supervise=clip requires --clip_feature_pt (got {!r})'.format(clip_feature_pt)
            )
        clip_features = _load_clip_feature_dict(clip_feature_pt)
        train_blur_feature = test_blur_feature = None
    else:
        train_blur_feature_path = os.path.join(base_path,'Image_feature',"{}_train.pt".format(feature_tag))
        train_blur_feature = torch.load(train_blur_feature_path,weights_only=False)
        test_blur_feature_path = os.path.join(base_path,'Image_feature',"{}_test.pt".format(feature_tag))
        test_blur_feature = torch.load(test_blur_feature_path,weights_only=False)
        clip_features = None

    def _make_pair(eeg, feats_or_clip, index_dict, is_test=False):
        if use_clip:
            return ClipPair_dataset(
                eeg, clip_features, index_dict, use_filter, low_freq, high_freq, select_period
            )
        blur = test_blur_feature if is_test else train_blur_feature
        return Pair_dataset(
            eeg, blur, index_dict, view_levels, use_filter, low_freq, high_freq, select_period
        )

    eeg_data = []

    if cross_sub == False:

        train_data_path = os.path.join(base_path,'preprocess_data','sub-{:02}'.format(sub),'train.pt')   
        loaded_data = torch.load(train_data_path,weights_only=False)
        loaded_data['eeg'] = torch.from_numpy(loaded_data['eeg'])

        eeg_data    = loaded_data['eeg'][:,:,selected_idx].mean(axis=1)
        index_dict  = loaded_data['img'][:,0]

        # random split validation data
        random_index     = np.random.permutation(eeg_data.shape[0])

        train_eeg_data   = eeg_data[random_index[:int(eeg_data.shape[0]*0.95)]]
        train_index_dict = index_dict[random_index[:int(eeg_data.shape[0]*0.95)]]

        val_eeg_data   = eeg_data[random_index[int(eeg_data.shape[0]*0.95):]]
        val_index_dict = index_dict[random_index[int(eeg_data.shape[0]*0.95):]]

        train_dataset  =  _make_pair(train_eeg_data, None, train_index_dict, is_test=False)
        val_dataset    =  _make_pair(val_eeg_data, None, val_index_dict, is_test=False)

        test_data_path = os.path.join(base_path,'preprocess_data','sub-{:02}'.format(sub),'test.pt')   
        loaded_data = torch.load(test_data_path,weights_only=False)
        loaded_data['eeg'] = torch.from_numpy(loaded_data['eeg'])
        test_eeg_data    = loaded_data['eeg'][:,:,selected_idx].mean(axis=1)
        test_index_dict  = loaded_data['img'][:,0]

        test_dataset = _make_pair(test_eeg_data, None, test_index_dict, is_test=True)

    else:

        train_eeg_data = []
        val_eeg_data   = []
        test_eeg_data  = []

        train_index_dict = []
        val_index_dict   = []
        test_index_dict  = []
        for i in range(1,11):
            if i == sub:
                data_path   = os.path.join(base_path,'preprocess_data','sub-{:02}'.format(i),'test.pt')   
                loaded_data = torch.load(data_path,weights_only=False)
                loaded_data['eeg'] = torch.from_numpy(loaded_data['eeg'])

                test_eeg_data    = loaded_data['eeg'][:,:,selected_idx].mean(axis=1)
                test_index_dict  = loaded_data['img'][:,0]

            else:
                data_path = os.path.join(base_path,'preprocess_data','sub-{:02}'.format(i),'train.pt')   
                loaded_data = torch.load(data_path,weights_only=False)
                loaded_data['eeg'] = torch.from_numpy(loaded_data['eeg'])
                eeg_data    = loaded_data['eeg'][:,:,selected_idx].mean(axis=1)

                random_index = np.random.permutation(eeg_data.shape[0])
                train_eeg_data.append(eeg_data[random_index[:int(eeg_data.shape[0]*0.95)]])
                train_index_dict.extend(loaded_data['img'][:,0][random_index[:int(eeg_data.shape[0]*0.95)]])


                val_eeg_data.append(eeg_data[random_index[int(eeg_data.shape[0]*0.95):]])
                val_index_dict.extend(loaded_data['img'][:,0][random_index[int(eeg_data.shape[0]*0.95):]])

        train_eeg_data = torch.cat(train_eeg_data,dim=0)
        val_eeg_data   = torch.cat(val_eeg_data,dim=0)

        train_dataset = _make_pair(train_eeg_data, None, train_index_dict, is_test=False)
        val_dataset   = _make_pair(val_eeg_data, None, val_index_dict, is_test=False)
        test_dataset  = _make_pair(test_eeg_data, None, test_index_dict, is_test=True)

    return  train_dataset,val_dataset,test_dataset


class ClipLoss(nn.Module):
    def __init__(self):
        super().__init__()
       
    def compute_ranking_weights(self,loss_list):
        sorted_indices = torch.argsort(loss_list)
        weights = torch.zeros_like(loss_list)
        for i, idx in enumerate(sorted_indices):
            weights[idx] = 1 / (i + 1)
        return weights


    def forward(self, eeg_features, img_features, logit_scale):
        device = eeg_features.device
        logits_per_eeg = logit_scale * eeg_features @ img_features.T

        num_logits = logits_per_eeg.shape[0]
        labels = torch.arange(num_logits, device=device, dtype=torch.long)
        eeg_loss = F.cross_entropy(logits_per_eeg, labels, reduction='none')

        logits_per_img = logit_scale * img_features @ eeg_features.T
        num_logits = logits_per_img.shape[0]
        labels = torch.arange(num_logits, device=device, dtype=torch.long)
        image_loss = F.cross_entropy(logits_per_img, labels, reduction='none')
        return eeg_loss,image_loss


def get_test_accu(model, params, test_dataloader, device):
    """In-batch retrieval metrics. 2-way uses fixed offset +1 (deterministic)."""

    total = 0
    top1 = 0
    top3 = 0
    top5 = 0
    two_way = 0
    model.eval()
    use_clip = params.get('image_supervise', 'multifreq') == 'clip'

    with torch.no_grad():
        for i, data in enumerate(test_dataloader):
            teeg = data['eeg'].to(device)
            tfea = F.normalize(model(teeg), dim=-1)
            if use_clip:
                embed = data['clip'].to(device)
            else:
                img_list = torch.cat([data[k][:, None].to(device) for k in params['blur_level']], 1)
                embed = model.get_image_feature(img_list)
            embed = F.normalize(embed, dim=-1)
            similarity = tfea @ embed.transpose(-1, -2)
            _, indices = similarity.topk(5)
            indices = indices.cpu().detach()
            label = torch.arange(0, teeg.shape[0])

            top1 += (label[:, None] == indices[:, :1]).sum()
            top3 += (label[:, None].expand(-1, 3) == indices[:, :3]).any(1).sum()
            top5 += (label[:, None].expand(-1, 5) == indices).any(1).sum()
            # Deterministic 2-way: correct vs gallery item at index (i+1) % B
            B = teeg.shape[0]
            if B >= 2:
                neg = (torch.arange(B, device=similarity.device) + 1) % B
                diag = similarity.diag()
                two_way += (diag > similarity[torch.arange(B, device=similarity.device), neg]).sum().cpu()
            else:
                two_way += B
            total += teeg.shape[0]
        top1_acc = float(top1) / float(total)
        top3_acc = float(top3) / float(total)
        top5_acc = float(top5) / float(total)
        two_way_acc = float(two_way) / float(total)
    return top1_acc, top3_acc, top5_acc, two_way_acc


def train(params,logger): 
    
    set_seed(params['seed'])
    base_path = params['data_path']
    print(base_path)
    use_clip = params.get('image_supervise', 'multifreq') == 'clip'
    # CLIP-style temperature: logit_scale = 1 / tau  (default tau=0.07)
    contrastive_temp = float(params.get('contrastive_temp', 0.07))
    logit_scale = 1.0 / max(contrastive_temp, 1e-8)
    normalize_embeds = bool(params.get('normalize_embeds', True))

    train_dataset,val_dataset,test_dataset = get_dataset(
        base_path, params['sub'], params['cross_subject'], params['select_chs'],
        params['use_filter'], params['low_freq'], params['high_freq'], params['select_period'],
        params['blur_level'], params['feature_tag'],
        image_supervise=params.get('image_supervise', 'multifreq'),
        clip_feature_pt=params.get('clip_feature_pt'),
    )

    print('Dataset size',len(train_dataset),len(val_dataset),len(test_dataset))

    train_loader = torch.utils.data.DataLoader(train_dataset,batch_size = params['train_batch_size'],shuffle=True,drop_last=True)
    val_loader   = torch.utils.data.DataLoader(dataset=val_dataset, batch_size = len(val_dataset), shuffle=False)
    test_loader  = torch.utils.data.DataLoader(dataset=test_dataset, batch_size = len(test_dataset), shuffle=False)

    n_views = len(params['blur_level']) if params.get('blur_level') else 0
    model = models.__dict__[str(params['net_name'])](
        len(params['select_chs']),
        1024,
        params['select_period'][1]-params['select_period'][0],
        fusion_mode=params.get('fusion_mode', 'static'),
        lambda_dyn=params.get('lambda_dyn', 1.0),
        layer_fuse=params.get('layer_fuse', 'none'),
        max_freq_views=max(50, n_views + 8),
        eeg_temporal=params.get('eeg_temporal', 'global_mlp'),
        eeg_pool_len=params.get('eeg_pool_len', 10),
    ).to(device)
    if (not use_clip) and hasattr(model, 'set_view_kinds') and params.get('blur_level'):
        model.set_view_kinds(params['blur_level'])
    # R13.1 CLIP mode: freeze unused image-fusion params (EEG path only)
    if use_clip:
        for name, p in model.named_parameters():
            if name.startswith(('learned_scale', 'default_feature', 'img_adapter',
                                'freq_proj', 'freq_embed', 'freq_gate', 'layer_proj',
                                'layer_proj_l3', 'layer_proj_l4', 'layer_alpha',
                                'lf_dim_scale', 'hf_layer_proj')):
                p.requires_grad = False
    optimizier   = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=params['lr'],
    )

    criterion = ClipLoss()

    best_val_accu = -1.0
    select_model = None

    saved_metirc = {
        'contrastive_temp': contrastive_temp,
        'logit_scale': logit_scale,
        'normalize_embeds': normalize_embeds,
    }
    loss_points = []
    val_points_top1 = []
    val_points_top3 = []
    val_points_top5 = []
    val_points_2way = []

    for e in range(params['epoch']):
        model.train()
        step = 0
        all_loss = 0
        for data in tqdm.tqdm(train_loader):
            optimizier.zero_grad()

            x = data['eeg'].to(device)

            if use_clip:
                img_f = data['clip'].to(device)
                if params['mixup'] == True:
                    rand_index = np.random.permutation(x.shape[0])
                    lam = np.random.beta(0.2, 0.2)
                    x = lam * x + (1 - lam) * x[rand_index]
                    img_f = lam * img_f + (1 - lam) * img_f[rand_index]
                eeg_f = model(x)
            else:
                img_list = torch.cat([data[k][:,None].to(device) for k in params['blur_level']],1)
                if params['mixup'] == True:
                    rand_index = np.random.permutation(x.shape[0])
                    lam   = np.random.beta(0.2, 0.2)
                    x   = lam * x + (1 - lam) * x[rand_index]
                    img_list = lam * img_list + (1 - lam)*img_list[rand_index]
                eeg_f  = model(x)
                img_f  = model.get_image_feature(img_list)

            # Train / eval use the same cosine space (L2 both sides + temperature)
            if normalize_embeds:
                eeg_f = F.normalize(eeg_f, dim=-1)
                img_f = F.normalize(img_f, dim=-1)

            eeg_loss, img_loss = criterion(eeg_f, img_f, logit_scale)
            loss = (eeg_loss.mean() + img_loss.mean() ) / 2

            loss.backward()
            optimizier.step()

            step += 1
            all_loss += loss.detach().cpu()

        train_loss = all_loss/step
        loss_points.append(train_loss.detach().cpu().numpy())

        # Val-only during training (no per-epoch Test peek → stricter isolation)
        model.eval()
        val_top1_acc, val_top3_acc, val_top5_acc, val_2way = get_test_accu(
            model, params, val_loader, device)
        val_points_top1.append(val_top1_acc)
        val_points_top3.append(val_top3_acc)
        val_points_top5.append(val_top5_acc)
        val_points_2way.append(val_2way)

        if best_val_accu < val_top1_acc:
            select_model = copy.deepcopy(model.state_dict())
            best_val_accu = val_top1_acc
            saved_metirc['val_top1_acc'] = val_top1_acc
            saved_metirc['val_top3_acc'] = val_top3_acc
            saved_metirc['val_top5_acc'] = val_top5_acc
            saved_metirc['val_2way_acc'] = val_2way
            saved_metirc['select_epoch'] = e

        logger.info(
            'VAL  EMBED:  epoch:{},train_loss:{:.3},top_1_acc:{:.3},top_3_acc:{:.3},'
            'top_5_acc:{:.3},two_way:{:.3}'.format(
                e, train_loss, val_top1_acc, val_top3_acc, val_top5_acc, val_2way))

    if select_model is None:
        select_model = copy.deepcopy(model.state_dict())
        best_val_accu = val_points_top1[-1] if val_points_top1 else 0.0

    saved_metirc['train_loss_points'] = loss_points
    saved_metirc['val_top1_acc_points'] = val_points_top1
    saved_metirc['val_top3_acc_points'] = val_points_top3
    saved_metirc['val_top5_acc_points'] = val_points_top5
    saved_metirc['val_2way_acc_points'] = val_points_2way
    saved_metirc['best_val_top1_acc'] = best_val_accu

    # Save val-selected ckpt only (no test-selected best.pth)
    select_path = os.path.join(
        params['save_path'],
        '{}_subject{}_select.pth'.format(params["net_name"], params['sub']),
    )
    torch.save(select_model, select_path)

    # Final Test once on select.pth
    model.load_state_dict(select_model)
    model.eval()
    test_top1_acc, test_top3_acc, test_top5_acc, test_2way = get_test_accu(
        model, params, test_loader, device)
    saved_metirc['test_top1_acc'] = test_top1_acc
    saved_metirc['test_top3_acc'] = test_top3_acc
    saved_metirc['test_top5_acc'] = test_top5_acc
    saved_metirc['test_2way_acc'] = test_2way
    logger.info(
        'TEST (select.pth once): top_1={:.3},top_3={:.3},top_5={:.3},two_way={:.3} '
        '(val_top1={:.3}, select_epoch={})'.format(
            test_top1_acc, test_top3_acc, test_top5_acc, test_2way,
            best_val_accu, saved_metirc.get('select_epoch', -1)))

    # D2: dump fusion weights from val-selected checkpoint (for paper analysis)
    if (not use_clip) and params.get('fusion_mode', 'static') != 'static':
        model.load_state_dict(select_model)
        model.eval()
        dump_path = os.path.join(params['save_path'],
                                 '{}_subject{}_fusion_weights.pt'.format(params["net_name"], params['sub']))
        all_delta, all_rates_mean, all_keys = [], [], []
        with torch.no_grad():
            for data in test_loader:
                img_list = torch.cat([data[k][:, None].to(device) for k in params['blur_level']], 1)
                _, info = model.get_image_feature(img_list, return_weights=True)
                # mean over feature dim -> B x (N+4)
                rates_md = info['rates'].mean(dim=-1).cpu()
                all_rates_mean.append(rates_md)
                if info['delta'] is not None:
                    all_delta.append(info['delta'].cpu())
                if 'x_key' in data:
                    all_keys.extend(list(data['x_key']))
        rates_cat = torch.cat(all_rates_mean, 0)  # T x (N+4)
        N = len(params['blur_level'])
        n_def = rates_cat.shape[1] - N
        view_keys = list(params['blur_level'])
        lf_idx = [i for i, k in enumerate(view_keys) if str(k).startswith('lf')]
        hf_idx = [i for i, k in enumerate(view_keys) if str(k).startswith('hf')]
        payload = {
            'fusion_mode': params['fusion_mode'],
            'freq_config': params.get('freq_config'),
            'blur_level': view_keys,
            'rates_mean_over_dim': rates_cat,                 # T x (N+4)
            'rates_var_across_images': rates_cat.var(dim=0),  # N+4
            'weight_sum_lf': rates_cat[:, lf_idx].sum(dim=1) if lf_idx else None,
            'weight_sum_hf': rates_cat[:, hf_idx].sum(dim=1) if hf_idx else None,
            'weight_sum_default': rates_cat[:, N:].sum(dim=1),
            'n_views': N,
            'n_default': n_def,
            'keys': all_keys,
        }
        if all_delta:
            delta_cat = torch.cat(all_delta, 0)  # T x N x 1
            payload['delta'] = delta_cat
            payload['delta_mean_abs'] = delta_cat.abs().mean(dim=0).squeeze(-1)
        # For 6LF+6HF configs the first half keys are LF; for 12LF both halves are LF —
        # still saved under weight_sum_lf / weight_sum_hf for uniform analysis.
        torch.save(payload, dump_path)
        logger.info('Saved fusion weight dump: {}'.format(dump_path))

    if params['save_feature'] and not use_clip:
        model.load_state_dict(select_model)
        model.eval()
        model_output_features_train = {}
        image_list_feature_train    = {}
        for data in tqdm.tqdm(train_dataset):
            x   = data['eeg'][None].to(device)
            img_list = torch.cat([data[k][None,None].to(device) for k in params['blur_level']],1)

            key = data['x_key']
            model_output = model(x)
            img_f  = model.get_image_feature(img_list)

            model_output_features_train[key] = model_output[0].detach().cpu()
            image_list_feature_train[key]  = img_f[0].detach().cpu()

        if not os.path.exists(os.path.join(root_dir,'saved_files', 'model_feature',os.path.basename(__file__),params['net_name'])): 
            os.makedirs(os.path.join(root_dir,'saved_files', 'model_feature',os.path.basename(__file__),params['net_name']))

        torch.save({'eeg_output':model_output_features_train,'img_output':image_list_feature_train}, os.path.join(root_dir,'saved_files', 'model_feature',os.path.basename(__file__),params['net_name'],'RN50_features_train_sub_{}_2.pt'.format(params['sub'])))

        model_output_features_test = {}
        image_list_feature_test    = {}

        for data in test_dataset:
            x = data['eeg'][None].to(device)
            img_list = torch.cat([data[k][None,None].to(device) for k in params['blur_level']],1)

            key = data['x_key']
            model_output = model(x)
            img_f  = model.get_image_feature(img_list)

            model_output_features_test[key] = model_output[0].detach().cpu()
            image_list_feature_test[key]  = img_f[0].detach().cpu()
            
        torch.save({'eeg_output':model_output_features_test,'img_output':image_list_feature_test}, os.path.join(root_dir,'saved_files', 'model_feature',os.path.basename(__file__),params['net_name'],'RN50_features_test_sub_{}_2.pt'.format(params['sub'])))

    return saved_metirc


def _resolve_multiblur_keys(data_path, feature_tag='MultiBlur_RN50'):
    """Peek MultiBlur_*.pt top-level keys; fall back to LVBP kernel strings."""
    pt = os.path.join(data_path, 'Image_feature', '{}_train.pt'.format(feature_tag))
    if not os.path.isfile(pt):
        return [str(k) for k in LVBP_KERNELS]
    blob = torch.load(pt, weights_only=False, map_location='cpu')
    keys = list(blob.keys())
    # Prefer numeric / kernel-like order if present
    preferred = [str(k) for k in LVBP_KERNELS]
    if all(k in blob for k in preferred):
        return preferred
    if all(k in blob for k in LVBP_KERNELS):
        return list(LVBP_KERNELS)
    return keys


def _parse_seeds(s):
    return [int(x.strip()) for x in str(s).split(',') if x.strip()]


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--net_name', type=str, default = 'Brain_Visual_Encoder_EEG')
    parser.add_argument('--epoch',    type=int, default=200)
    parser.add_argument('--train_batch_size', type=int, default=1024)
    parser.add_argument('--test_batch_size',  type=int, default=200)
    parser.add_argument('--lr',       type=float, default=0.001)
    parser.add_argument('--mixup',    type=bool,  default=False)
    parser.add_argument('--freq_config', type=str, default='rgb_gauss_lf12',
                        choices=list_configs(),
                        help='Frequency-view experiment config (incl. multiblur)')
    parser.add_argument('--fusion_mode', type=str, default='static',
                        choices=['static', 'dyn_indep', 'dyn_ctx'],
                        help='Image multi-view fusion: static LVBP / Dyn-indep / Dyn-ctx (D2)')
    parser.add_argument('--lambda_dyn', type=float, default=1.0,
                        help='Fixed scale on dynamic residual (not learnable)')
    parser.add_argument('--layer_fuse', type=str, default='none',
                        choices=['none', 'concat', 'weighted', 'asym', 'asym_w'],
                        help='Exp3: none/concat/weighted; asym=LF dim-scale L4 + HF concat; '
                             'asym_w=LF dim-scale L4 + HF learnable L3/L4')
    parser.add_argument('--feature_tag', type=str, default=None,
                        help='Override feature tag (default from freq_config; L3L4 uses *_L3L4_RN50)')
    parser.add_argument('--seeds', type=str, default='21',
                        help='Comma-separated seeds, e.g. 21 or 21,42,2026')
    parser.add_argument('--eeg_temporal', type=str, default='global_mlp',
                        choices=['global_mlp', 'pool50', 'mlp_to50',
                                 'win5_nonoverlap', 'win6_equal_overlap', 'win6_unequal_overlap',
                                 'win6_uneq_mlp', 'win6_uneq_conv', 'win6_uneq_conv_res'],
                        help='Exp4/4-sup EEG temporal path. Default global_mlp=⑨ original. '
                             'pool50=4.1; mlp_to50=4.5; win6_uneq_*=4.6–4.9 on 4.4 windows')
    parser.add_argument('--eeg_pool_len', type=int, default=10,
                        help='Per-window output length k (avg-pool / MLP / conv modes)')
    parser.add_argument('--blur_level', type=list, default=None)
    parser.add_argument('--use_filter', type=bool,  default=False)
    parser.add_argument('--low_freq',   type=float, default=0.1)
    parser.add_argument('--high_freq',  type=float, default=50.0)
    parser.add_argument('--save_feature',  type=bool, default=False)
    parser.add_argument('--cross_subject', type=bool, default=False)
    parser.add_argument(
        '--image_supervise', type=str, default='multifreq',
        choices=['multifreq', 'clip'],
        help='Image side for contrastive training: multifreq=MultiFreq+D2+RN50 (control); '
             'clip=R13.1 frozen OpenCLIP ViT-H of raw RGB (unified recon space)',
    )
    parser.add_argument(
        '--clip_feature_pt', type=str, default=None,
        help='Path to image_clip_vit_h.pt (required when --image_supervise clip)',
    )
    parser.add_argument(
        '--subjects', type=str, default='1-10',
        help='Subjects to train, e.g. 1 or 1-10 or 1,2,3',
    )
    parser.add_argument(
        '--contrastive_temp', type=float, default=0.07,
        help='CLIP-style temperature tau; logit_scale=1/tau (applied to both clip and multifreq)',
    )
    parser.add_argument(
        '--normalize_embeds', type=int, default=1, choices=[0, 1],
        help='1=L2-normalize EEG and image embeds in train (match eval cosine). Default on.',
    )
    
    args = parser.parse_args()
    use_clip = args.image_supervise == 'clip'
    freq_cfg = get_experiment_config(args.freq_config)
    data_path = os.path.join(os.path.dirname(root_dir), 'data', 'things-eeg')

    default_clip_pt = os.path.join(root_dir, 'logs', 'recon_cache', 'features', 'image_clip_vit_h.pt')
    clip_feature_pt = args.clip_feature_pt or (default_clip_pt if use_clip else None)
    if use_clip and (not clip_feature_pt or not os.path.isfile(clip_feature_pt)):
        raise FileNotFoundError(
            'R13.1 needs CLIP cache at {}. Run: bash scripts/run_r13_1_retrieval.sh '
            '(or python scripts/r13_ensure_clip_cache.py)'.format(clip_feature_pt)
        )

    feature_tag = args.feature_tag if args.feature_tag else freq_cfg['feature_tag']
    if (not use_clip) and args.layer_fuse != 'none' and args.feature_tag is None:
        # auto switch to L3L4 feature tag unless user overrides
        if feature_tag.endswith('_RN50'):
            feature_tag = feature_tag[:-5] + '_L3L4_RN50'
        else:
            feature_tag = feature_tag + '_L3L4'

    if use_clip:
        blur_level = []  # unused; image side = CLIP dict
        # R13: no MultiFreq fusion; keep fusion_mode=static so image branch stays inert
        fusion_mode = 'static'
        layer_fuse = 'none'
    else:
        if args.blur_level is not None:
            blur_level = args.blur_level
        elif freq_cfg.get('is_multiblur'):
            blur_level = _resolve_multiblur_keys(data_path, feature_tag)
        else:
            blur_level = freq_view_keys(args.freq_config)
        fusion_mode = args.fusion_mode
        layer_fuse = args.layer_fuse

    seeds = _parse_seeds(args.seeds)
    seed_tag = 's' + '-'.join(str(s) for s in seeds)

    def _parse_subjects(s):
        out = []
        for part in str(s).split(','):
            part = part.strip()
            if not part:
                continue
            if '-' in part:
                a, b = part.split('-', 1)
                out.extend(range(int(a), int(b) + 1))
            else:
                out.append(int(part))
        return out

    subjects = _parse_subjects(args.subjects)

    # Loss tag: distinguish L2+temperature runs from legacy unnormalized EEG
    t_tag = str(args.contrastive_temp).replace('.', 'p')
    loss_tag = 'nL2_t{}'.format(t_tag) if args.normalize_embeds else 'unnorm_t{}'.format(t_tag)

    # log folder: include fusion / lambda / layer_fuse / eeg_temporal / seed
    if args.net_name != 'Brain_Visual_Encoder_EEG':
        net_name = args.net_name
    elif use_clip:
        parts = ['r13_clip', loss_tag]
        if args.eeg_temporal != 'global_mlp':
            parts.append('eeg_{}'.format(args.eeg_temporal))
            if args.eeg_temporal not in ('pool50', 'mlp_to50'):
                parts.append('k{}'.format(args.eeg_pool_len))
        parts.append(seed_tag)
        net_name = '_'.join(parts)
    else:
        parts = [args.freq_config]
        if fusion_mode != 'static':
            ld_tag = str(args.lambda_dyn).replace('.', 'p')
            parts.append('{}_ld{}'.format(fusion_mode, ld_tag))
        if layer_fuse != 'none':
            parts.append('lfuse_{}'.format(layer_fuse))
        if args.eeg_temporal != 'global_mlp':
            parts.append('eeg_{}'.format(args.eeg_temporal))
            if args.eeg_temporal not in ('pool50', 'mlp_to50'):
                parts.append('k{}'.format(args.eeg_pool_len))
        parts.append(loss_tag)
        parts.append(seed_tag)
        net_name = '_'.join(parts)

    model_cls = 'Brain_Visual_Encoder_EEG'
    params = {
        'net_name': model_cls,
        'log_name': net_name,
        'freq_config': args.freq_config if not use_clip else 'clip_vit_h',
        'fusion_mode': fusion_mode,
        'lambda_dyn': args.lambda_dyn,
        'layer_fuse': layer_fuse,
        'eeg_temporal': args.eeg_temporal,
        'eeg_pool_len': args.eeg_pool_len,
        'feature_tag': feature_tag if not use_clip else 'OpenCLIP_ViT-H-14',
        'image_supervise': args.image_supervise,
        'clip_feature_pt': clip_feature_pt,
        'contrastive_temp': args.contrastive_temp,
        'normalize_embeds': bool(args.normalize_embeds),
        'epoch': args.epoch,
        'train_batch_size': args.train_batch_size,
        'test_batch_size':  args.test_batch_size,
        'lr':    args.lr,
        'mixup': args.mixup,
        'blur_level': blur_level,
        'use_filter': args.use_filter,
        'low_freq':  args.low_freq,
        'high_freq': args.high_freq,
        'save_feature':args.save_feature,
        'select_chs':['Fp1', 'Fp2', 'AF7', 'AF3', 'AFz', 'AF4', 'AF8', 'F7', 'F5', 'F3',
                        'F1', 'F2', 'F4', 'F6', 'F8', 'FT9', 'FT7', 'FC5', 'FC3', 'FC1', 
                        'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10', 'T7', 'C5', 'C3', 'C1',
                        'Cz', 'C2', 'C4', 'C6', 'T8', 'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 
                        'CPz', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10', 'P7', 'P5', 'P3', 'P1',
                        'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8',
                        'O1', 'Oz', 'O2'],

        'select_period': [0,250],
        'save_path':os.path.join(root_dir,'logs',os.path.basename(__file__),net_name,time.strftime('%Y-%m-%d-%H-%M')),
        'data_path': data_path,
        'cross_subject':args.cross_subject,
        'seeds': seeds,
        'subjects': subjects,
    }
    
    if not os.path.exists(params['save_path']):
        os.makedirs(params['save_path'])

    with open(os.path.join(params['save_path'],"config.json"), "w") as outfiles:  
        json.dump(params, outfiles, indent = 4)

    logger = create_logger(params['save_path'])
    logger.info(
        'image_supervise={} freq_config={} fusion_mode={} lambda_dyn={} layer_fuse={} '
        'eeg_temporal={} eeg_pool_len={} feature_tag={} clip_pt={} '
        'normalize_embeds={} contrastive_temp={} logit_scale={:.4f} '
        'seeds={} subjects={} views={}'.format(
            params['image_supervise'], params['freq_config'], params['fusion_mode'],
            params['lambda_dyn'], params['layer_fuse'], params['eeg_temporal'],
            params['eeg_pool_len'], params['feature_tag'], params.get('clip_feature_pt'),
            params['normalize_embeds'], params['contrastive_temp'],
            1.0 / max(params['contrastive_temp'], 1e-8),
            seeds, subjects, params['blur_level']))
    all_metrics = []

    for seed in seeds:
        for sub in subjects:
            logger.info('Training subject {} with seed {}'.format(sub, seed))
            params['seed'] = seed
            params['sub'] = sub
            all_metrics.append(train(params, logger))

    logger.info('===============================================================')
    logger.info('Test metrics (select.pth by Val Top-1; Test evaluated once)')
    top_1_accs = [m['test_top1_acc'] for m in all_metrics]
    top_3_accs = [m['test_top3_acc'] for m in all_metrics]
    top_5_accs = [m['test_top5_acc'] for m in all_metrics]
    two_ways = [m.get('test_2way_acc', float('nan')) for m in all_metrics]
    val_tops = [m.get('best_val_top1_acc', float('nan')) for m in all_metrics]
    logger.info('val_top1_accs: {}'.format(val_tops))
    logger.info('top_1_accs: {}'.format(top_1_accs))
    logger.info('top_3_accs: {}'.format(top_3_accs))
    logger.info('top_5_accs: {}'.format(top_5_accs))
    logger.info('two_way_accs: {}'.format(two_ways))
    logger.info('AVG val_top1: {:.3f}'.format(np.nanmean(val_tops)))
    logger.info('AVG top_1_acc: {:.3f}'.format(np.mean(top_1_accs)))
    logger.info('AVG top_3_acc: {:.3f}'.format(np.mean(top_3_accs)))
    logger.info('AVG top_5_acc: {:.3f}'.format(np.mean(top_5_accs)))
    logger.info('AVG two_way: {:.3f}'.format(np.nanmean(two_ways)))

    all_metrics = pd.DataFrame(all_metrics)
    all_metrics.to_csv(os.path.join(params['save_path'],"all_metrics.csv"),index=False)
