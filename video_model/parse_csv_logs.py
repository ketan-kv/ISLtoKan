import pandas as pd
from pathlib import Path

_HERE = Path(__file__).resolve().parent

def parse_all_fold_logs():
    print("=" * 86)
    print("  EXACT CSV LOG PARSING -- TRUE PEAK VAL ACCURACY vs BEST VAL LOSS")
    print("=" * 86)
    print(f"  {'Fold':<6} {'Val Signers':<26} {'True Peak Acc':<15} {'Peak Epoch':<12} {'Best Val Loss':<15} {'Loss Epoch':<12}")
    print("  " + "-" * 84)

    signer_map = {
        0: "S01",
        1: "S02",
        2: "S03",
        3: "S04, S07",
        4: "S05, S06, S08, unknown",
    }

    peak_accs = []

    for f in range(5):
        csv_path = _HERE / f"training_log_fold{f}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            
            # True max val accuracy row
            max_acc_idx = df['val_acc'].idxmax()
            max_acc_row = df.loc[max_acc_idx]
            peak_acc = max_acc_row['val_acc'] * 100
            peak_epoch = int(max_acc_row['epoch'])
            peak_accs.append(peak_acc)
            
            # Best val loss row
            min_loss_idx = df['val_loss'].idxmin()
            min_loss_row = df.loc[min_loss_idx]
            best_loss = min_loss_row['val_loss']
            loss_epoch = int(min_loss_row['epoch'])
            
            signers = signer_map.get(f, f"Fold {f}")
            print(f"  Fold {f:<2} : {signers:<26} {peak_acc:>6.2f}%         Epoch {peak_epoch:<6} {best_loss:>8.4f}        Epoch {loss_epoch:<6}")
        else:
            print(f"  Fold {f:<2} : Missing log file")

    if peak_accs:
        mean_peak = sum(peak_accs) / len(peak_accs)
        import numpy as np
        std_peak = float(np.std(peak_accs))
        print("  " + "-" * 84)
        print(f"  TRUE MEAN PEAK 5-FOLD CROSS-VALIDATION ACCURACY : {mean_peak:.2f}% ± {std_peak:.2f}%")
    print("=" * 86)

if __name__ == "__main__":
    parse_all_fold_logs()
