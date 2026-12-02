"""Generate deterministic synthetic card transactions for local development."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


def generate_transactions(
    rows: int = 50_000,
    fraud_rate: float = 0.005,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a synthetic transaction dataset with a fraud rate below one percent.

    Args:
        rows: Number of transactions to generate.
        fraud_rate: Requested fraud proportion; must be greater than zero and below 1%.
        seed: Seed for NumPy's random number generator.

    Returns:
        Transactions with Time, Amount, V1-V28, and Class columns.

    Raises:
        ValueError: If the requested size or fraud rate cannot produce a prevalence
            below 1%.
    """
    if rows < 101:
        raise ValueError("rows must be at least 101 to keep fraud prevalence below 1%.")
    if not 0.0 < fraud_rate < 0.01:
        raise ValueError("fraud_rate must be greater than 0 and less than 0.01.")

    fraud_count = max(1, int(rows * fraud_rate))
    if fraud_count / rows >= 0.01:
        raise ValueError("The requested row count and fraud rate would produce 1% or more fraud.")

    rng = np.random.default_rng(seed)
    with tqdm(total=3, desc="Generating synthetic transactions", unit="step") as progress:
        fraud_mask = np.zeros(rows, dtype=bool)
        fraud_mask[rng.choice(rows, size=fraud_count, replace=False)] = True
        progress.update()

        times = np.linspace(0.0, 172_800.0, num=rows, endpoint=False)
        amounts = rng.lognormal(mean=3.3, sigma=1.1, size=rows)
        amounts[fraud_mask] = rng.lognormal(mean=4.2, sigma=1.0, size=fraud_count)

        features = rng.normal(0.0, 1.0, size=(rows, 28))
        fraud_shifts = {
            0: -2.0,
            2: 1.8,
            3: 2.4,
            9: -2.2,
            11: -2.0,
            13: -2.5,
            16: -2.1,
        }
        for column_index, shift in fraud_shifts.items():
            features[fraud_mask, column_index] += shift
        progress.update()

        data: dict[str, np.ndarray] = {
            "Time": times,
            **{f"V{i + 1}": features[:, i] for i in range(28)},
            "Amount": amounts,
            "Class": fraud_mask.astype(int),
        }
        frame = pd.DataFrame(data)
        progress.update()

    return frame


def main() -> None:
    """Generate a CSV dataset using command-line options."""
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic fraud-detection transactions."
    )
    parser.add_argument("--rows", type=int, default=50_000, help="Number of transactions.")
    parser.add_argument(
        "--fraud-rate",
        type=float,
        default=0.005,
        help="Target fraud proportion; must be below 0.01.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/creditcard.csv"),
        help="Output CSV path.",
    )
    args = parser.parse_args()

    transactions = generate_transactions(args.rows, args.fraud_rate, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    transactions.to_csv(args.output, index=False)
    prevalence = float(transactions["Class"].mean())
    print(
        f"Generated {len(transactions):,} transactions "
        f"({prevalence:.3%} fraud) at {args.output}"
    )


if __name__ == "__main__":
    main()
