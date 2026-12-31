"""Class-weight tuned cross-encoder: fine-tune all-MiniLM-L6-v2 on QEvasion pairs."""
from common import *

import math
import time
import yaml
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoTokenizer, AutoModel

class CrossEncoder(nn.Module):
    def __init__(self, encoder, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(encoder.config.hidden_size, len(LABELS))
    def forward(self, input_ids, attention_mask, token_type_ids):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
        denom = attention_mask.sum(dim=1).clamp(min=1).unsqueeze(-1)
        pooled = (h * attention_mask.unsqueeze(-1)).sum(dim=1) / denom
        return self.classifier(self.dropout(pooled))

def batches(enc, y, batch_size, shuffle=False, seed=42):
    ds = TensorDataset(torch.tensor(enc["input_ids"], dtype=torch.long), torch.tensor(enc["attention_mask"], dtype=torch.long),
                       torch.tensor(enc["token_type_ids"], dtype=torch.long), torch.tensor(y, dtype=torch.long))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, num_workers=0)

@torch.no_grad()
def predict(model, loader):
    model.eval(); ps = []
    for ids, mask, tt, _ in loader:
        logits = model(ids, mask, tt); ps.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(ps, axis=0).astype(np.float32)

def evaluate(model, loader, y):
    proba = predict(model, loader); pred = proba.argmax(1)
    return proba, pred, metric_dict(y, pred)

def main():
    cfg = yaml.safe_load((CFG_DIR / "experiment.yaml").read_text(encoding="utf-8"))
    set_seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", os.cpu_count() or 4)))
    fcfg = cfg["finetune"]
    tr = pd.read_parquet(DATA / "train.parquet"); te = pd.read_parquet(DATA / "test.parquet")
    y = tr.clarity_label.map(LABEL2ID).to_numpy(dtype=np.int64); yt = te.clarity_label.map(LABEL2ID).to_numpy(dtype=np.int64)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    log(f"Tokenizer loaded: {type(tok).__name__}, vocab={tok.vocab_size}, pad_id={tok.pad_token_id}, load_seconds={time.time()-t0:.1f}")
    def encode(df):
        enc = tok(df.question.astype(str).str.strip().tolist(), df.interview_answer.astype(str).str.strip().tolist(),
                  truncation=True, max_length=fcfg["max_length"], padding="max_length", return_token_type_ids=True)
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "token_type_ids": enc["token_type_ids"]}
    t0 = time.time(); etr = encode(tr); ete = encode(te); log(f"Pair tokenization: train={len(etr['input_ids'])}, test={len(ete['input_ids'])}; seconds={time.time()-t0:.1f}")
    lens_tr = np.asarray(etr["attention_mask"]).sum(1)
    log("Tokenized length train: mean=%.1f median=%.1f; truncated_at_max=%d/%d (%.1f%%); test mean=%.1f truncated=%d/%d" %
        (lens_tr.mean(), np.median(lens_tr), int((lens_tr == fcfg["max_length"]).sum()), len(tr), 100*(lens_tr == fcfg["max_length"]).mean(),
         np.asarray(ete["attention_mask"]).sum(1).mean(), int((np.asarray(ete["attention_mask"]).sum(1) == fcfg["max_length"]).sum()), len(te)))
    train_loader = batches(etr, y, fcfg["batch_size"], True, cfg["seed"]); test_loader = batches(ete, yt, fcfg["batch_size"], False)
    t0 = time.time()
    encoder = AutoModel.from_pretrained(str(MODEL_DIR), local_files_only=True, use_kernels=False)
    model = CrossEncoder(encoder, fcfg["dropout"])
    nparams = sum(p.numel() for p in model.parameters())
    log(f"CrossEncoder created: trainable params={nparams:,}; load_seconds={time.time()-t0:.1f}; threads={torch.get_num_threads()}")
    counts = np.bincount(y, minlength=len(LABELS)).astype(np.float32)
    weights = torch.tensor((counts.sum() / (len(LABELS) * counts)) ** 0.5, dtype=torch.float32)
    log("Sqrt-inverse-frequency class weights (Clear Reply, Ambivalent, Clear Non-Reply): " + str([round(float(w), 4) for w in weights]))
    lossfn = nn.CrossEntropyLoss(weight=weights, label_smoothing=fcfg["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=fcfg["learning_rate"], weight_decay=fcfg["weight_decay"])
    total_steps = math.ceil(len(tr) / fcfg["batch_size"]) * fcfg["epochs"]; warmup = int(total_steps * fcfg["warmup_ratio"])
    def lr_lambda(step):
        if step < warmup: return float(step + 1) / max(1, warmup)
        return max(0.0, float(total_steps - step) / max(1, total_steps - warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    history = []; global_step = 0; t_train = time.time(); model.train()
    for epoch in range(1, fcfg["epochs"] + 1):
        te0 = time.time(); losses = []; seen = 0; correct = 0
        for ids, mask, tt, yy in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(ids, mask, tt); loss = lossfn(logits, yy)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); global_step += 1
            losses.append(float(loss.detach())); seen += len(yy); correct += int((logits.detach().argmax(1) == yy).sum())
            if global_step % 20 == 0 or global_step == 1:
                log(f"Epoch {epoch} step {global_step}/{total_steps} loss={loss.item():.4f} lr={scheduler.get_last_lr()[0]:.3e} elapsed_epoch={time.time()-te0:.1f}s")
        rec = {"epoch": epoch, "steps": global_step, "mean_train_loss": float(np.mean(losses)), "train_accuracy_on_the_fly": correct / seen, "epoch_seconds": time.time()-te0}
        history.append(rec); log(f"Epoch {epoch} complete: {rec}")
    train_seconds = time.time() - t_train
    t0 = time.time(); proba, pred, met = evaluate(model, test_loader, yt); eval_seconds = time.time() - t0
    met.update({"model": "minilm_crossencoder_finetuned", "checkpoint": cfg["pretrained"]["checkpoint"], "revision": cfg["pretrained"]["revision"],
                "feature_dimension": 1536, "hidden_size": 384, "max_length": fcfg["max_length"], "batch_size": fcfg["batch_size"],
                "learning_rate": fcfg["learning_rate"], "epochs": fcfg["epochs"], "warmup_steps": warmup, "total_steps": total_steps,
                "weight_decay": fcfg["weight_decay"], "dropout": fcfg["dropout"], "label_smoothing": fcfg["label_smoothing"],
                "class_weights": [float(w) for w in weights], "trainable_params": int(nparams), "train_seconds": train_seconds,
                "eval_seconds": eval_seconds, "history": history, "lr_scheduler": "linear warmup then linear decay",
                "truncation_side": "right (tokenizer default)", "token_type_ids": True, "pooling": "attention-mask mean pooling"})
    save_json("metrics_crossencoder.json", met)
    pd.DataFrame({"id": [f"qevasion_test_{i:04d}" for i in range(len(te))], "source": "ailsntua/QEvasion", "gold": te.clarity_label.tolist(),
                  "prediction": [LABELS[i] for i in pred], **{f"prob_{lab}": proba[:, i] for i, lab in enumerate(LABELS)},
                  "correct": (pred == yt).astype(int), "evasion_label": te.evasion_label.tolist(), "url": te.url.tolist()}).to_csv(OUT / "predictions_crossencoder.csv", index=False, encoding="utf-8-sig")
    torch.save({"model_state_dict": model.state_dict(), "config": cfg, "labels": LABELS}, OUT / "minilm_crossencoder_qevasion.pt")
    log(f"CrossEncoder final test: acc={met['accuracy']:.4f}, macroP={met['macro_precision']:.4f}, macroR={met['macro_recall']:.4f}, macroF1={met['macro_f1']:.4f}; train_seconds={train_seconds:.1f}; eval_seconds={eval_seconds:.1f}; n_iteration={len(pred)}")
    log("CrossEncoder per-class F1: " + ", ".join(f"{k}={v['f1']:.4f}" for k, v in met["per_class"].items()))
    log("CrossEncoder confusion: " + str(met["confusion_matrix"]))

if __name__ == "__main__":
    main()
