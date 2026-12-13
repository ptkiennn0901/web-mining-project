"""Patch the GADBench clone and build its YelpChi graphs (homogeneous + heterogeneous) for 3 feature sets:
GADBench/datasets/{,hetero/}yelp        -> original 32 CARE-GNN features
GADBench/datasets/{,hetero/}yelp_fe     -> 32 original + 148 engineered features (z-scored)
GADBench/datasets/{,hetero/}yelp_sel    -> 32 original + 61 selected engineered features (z-scored; the report's 93)
Graph construction follows DGL FraudYelpDataset: relations from YelpChi.mat, seed-717 70/10/20 split,
self-loops added, plus GADBench's 10 semi-supervised masks (unused: all runs are fully supervised)."""
import os, random, numpy as np, torch, dgl
from scipy import io as sio
import common
GAD_DIR = str(common.GAD_DIR)
# --- Compatibility patches to the cloned repo (they do not change any model or the protocol) ---
# 1) XGBoost >= 2 removed tree_method='gpu_hist'; use 'hist' with an explicit device.
# 2) Some lines hardcode .cuda() and the CUDA-only KNN kernel, which crashes on CPU.
# 3) H2-FDetector checks list membership for ~3.8M YelpChi edges (tens of minutes per trial); a set gives the same result.
EVAL_OLD = '''    def eval(self, labels, probs):
        score = {}
        with torch.no_grad():
            if torch.is_tensor(labels):
                labels = labels.cpu().numpy()
            if torch.is_tensor(probs):
                probs = probs.cpu().numpy()
            score['AUROC'] = roc_auc_score(labels, probs)
            score['AUPRC'] = average_precision_score(labels, probs)
            labels = np.array(labels)
            k = labels.sum()
        score['RecK'] = sum(labels[probs.argsort()[-k:]]) / sum(labels)
        return score
'''
EVAL_NEW = '''    def eval(self, labels, probs):
        # AUC-ROC, AP (average precision = the paper's AUPRC), Macro-F1. RecK kept only for the repo's log lines.
        score = {}
        with torch.no_grad():
            if torch.is_tensor(labels):
                labels = labels.cpu().numpy()
            if torch.is_tensor(probs):
                probs = probs.detach().cpu().numpy()
            labels = np.asarray(labels).astype(int)
            probs = np.asarray(probs, dtype=np.float64)
            score['AUROC'] = roc_auc_score(labels, probs)
            score['AUPRC'] = average_precision_score(labels, probs)
            k = int(labels.sum())
        score['RecK'] = labels[probs.argsort()[-k:]].sum() / labels.sum()
        # Every detector scores the validation split first and the test split right after it,
        # so the threshold tuned on validation is the one applied to the test split.
        if len(labels) == int(self.val_mask.sum()):
            self._f1_thr, score['MacroF1'] = best_macro_f1_threshold(labels, probs)
        else:
            thr = getattr(self, '_f1_thr', 0.5)
            score['MacroF1'] = f1_score(labels, (probs >= thr).astype(int), average='macro')
        return score
'''
MACRO_F1_HELPER = '''from sklearn.metrics import f1_score


def best_macro_f1_threshold(labels, scores):
    # Threshold t (predict fake if score >= t) that maximises macro-F1 on these labels. Exact search over all cut points.
    labels = np.asarray(labels).astype(int); scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind='mergesort')
    s, y = scores[order], labels[order]
    P = y.sum(); N = len(y) - P
    tp = np.cumsum(y); fp = np.arange(1, len(y) + 1) - tp
    last = np.r_[s[1:] != s[:-1], True]            # cut only between distinct scores
    tp, fp, thr = tp[last], fp[last], s[last]
    fn = P - tp; tn = N - fp
    f1_pos = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(len(tp)), where=(2 * tp + fp + fn) > 0)
    f1_neg = np.divide(2 * tn, 2 * tn + fp + fn, out=np.zeros(len(tn)), where=(2 * tn + fp + fn) > 0)
    macro = (f1_pos + f1_neg) / 2
    i = int(np.argmax(macro))
    return float(thr[i]), float(macro[i])


'''
patches = {
    os.path.join(GAD_DIR, 'models', 'detector.py'): [
        ("tree_method='gpu_hist'", "tree_method='hist', device=self.train_config['device']"),
        ("probs = torch.tensor(self.model.predict_proba(X)[:, 1]).cuda()",
         "probs = torch.tensor(self.model.predict_proba(X)[:, 1]).to(self.train_config['device'])"),
        ('algorithm="bruteforce-sharemem"',
         'algorithm=("bruteforce-sharemem" if torch.cuda.is_available() else "bruteforce-blas")'),
        ("homo_labels.cuda()", "homo_labels.to(train_config['device'])"),
        ("homo_train_mask.cuda()", "homo_train_mask.to(train_config['device'])"),
        ("new_g.ndata['train_mask'].nonzero().squeeze(1).tolist())",
         "set(new_g.ndata['train_mask'].nonzero().squeeze(1).tolist()))"),
        # 4) Metrics: add Macro-F1 (threshold picked on validation, applied to test) next to AUC-ROC and AP.
        (EVAL_OLD, EVAL_NEW),
        ("class BaseDetector(object):", MACRO_F1_HELPER + "class BaseDetector(object):"),
    ],
    os.path.join(GAD_DIR, 'models', 'gnn.py'): [
        ("torch.tensor([0]).cuda()", "torch.tensor([0], device=in_degrees.device)"),
    ],
}
for path, reps in patches.items():
    src = open(path).read()
    for old, new in reps:
        if new in src:
            continue
        assert old in src, f'patch target not found in {path}: {old}'
        src = src.replace(old, new)
    open(path, 'w').write(src)
print('Setup done.')
def add_gadbench_masks(official_masks, labels, samples=20):
    # Same logic as the repo's preprocess.ipynb Dataset.split() for 'yelp'.
    n = labels.shape[0]
    train_masks = torch.zeros([n, 20]).bool(); val_masks = torch.zeros([n, 20]).bool(); test_masks = torch.zeros([n, 20]).bool()
    tr, va, te = official_masks
    train_masks[:, :10] = tr.repeat(10, 1).T
    val_masks[:, :10] = va.repeat(10, 1).T
    test_masks[:, :10] = te.repeat(10, 1).T
    random.seed(3407); np.random.seed(3407); torch.manual_seed(3407)
    index = list(range(n)); lab = labels.numpy()
    for i in range(10):
        pos_index = np.where(lab == 1)[0]
        neg_index = list(set(index) - set(pos_index))
        pos_train_idx = np.random.choice(pos_index, size=2 * samples, replace=False)
        neg_train_idx = np.random.choice(neg_index, size=8 * samples, replace=False)
        train_idx = np.concatenate([pos_train_idx[:samples], neg_train_idx[:4 * samples]])
        val_idx = np.concatenate([pos_train_idx[samples:], neg_train_idx[4 * samples:]])
        train_masks[train_idx, 10 + i] = 1
        val_masks[val_idx, 10 + i] = 1
        test_masks[index, 10 + i] = 1
        test_masks[train_idx, 10 + i] = 0
        test_masks[val_idx, 10 + i] = 0
    return train_masks, val_masks, test_masks


DS = os.path.join(GAD_DIR, 'datasets')
os.makedirs(os.path.join(DS, 'hetero'), exist_ok=True)
data = sio.loadmat(common.MAT)
fe = np.load(common.FEATURES, allow_pickle=True)
X_orig = fe['X_orig']
assert np.allclose(X_orig, np.asarray(data['features'].todense()))
zscore = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-8)
lab = torch.tensor(data['label'].squeeze(), dtype=torch.int64)
N = lab.shape[0]
tr, va, te = common.split(N)
split = {'train_mask': tr, 'val_mask': va, 'test_mask': te}
for suffix, X in [('', X_orig), ('_fe', zscore(common.feature_matrix('fe', fe).astype(np.float64))),
                  ('_sel', zscore(common.feature_matrix('sel', fe).astype(np.float64)))]:
    graph_data = {}
    for rel in ['net_rsr', 'net_rtr', 'net_rur']:
        adj = data[rel].tocoo()
        graph_data[('review', rel, 'review')] = (torch.tensor(adj.row, dtype=torch.int64), torch.tensor(adj.col, dtype=torch.int64))
    hg = dgl.heterograph(graph_data, num_nodes_dict={'review': N})
    hg.ndata['feature'] = torch.tensor(X, dtype=torch.float32)
    hg.ndata['label'] = lab
    for k, idx in split.items():
        m = torch.zeros(N, dtype=torch.bool); m[torch.tensor(idx)] = True
        hg.ndata[k] = m
    masks = add_gadbench_masks((hg.ndata['train_mask'], hg.ndata['val_mask'], hg.ndata['test_mask']), hg.ndata['label'])
    g = dgl.to_homogeneous(hg, ndata=['feature', 'label', 'train_mask', 'val_mask', 'test_mask'])
    g = dgl.to_simple(dgl.add_self_loop(g))
    h = hg
    for et in hg.canonical_etypes:
        h = dgl.add_self_loop(h, etype=et)
    h = dgl.to_simple(h)
    for graph in (g, h):
        graph.ndata['train_masks'], graph.ndata['val_masks'], graph.ndata['test_masks'] = masks
    dgl.save_graphs(os.path.join(DS, f'yelp{suffix}'), [g]); dgl.save_graphs(os.path.join(DS, 'hetero', f'yelp{suffix}'), [h])
    print('built yelp' + suffix, g, 'feat', g.ndata['feature'].shape, flush=True)
