#!/usr/bin/env python3
"""
Comparar dados pós-processados (FlightStream ETL) de forma simples

Lê CSVs já limpos (com colunas: alpha, cl, cd, cmy e opcionalmente 'caso'),
concatena com uma coluna 'caso' (derivada do nome do arquivo, se não existir),
plota comparativos e (opcionalmente) gera um CSV com diferenças em relação a um baseline.

Uso básico:
  python comparar_pos_processados.py \
      --in dados_aerodinamicos_limpos \
      --plots plots \
      --baseline CASO_BASE  # opcional (ex.: nome do arquivo sem _limpo)

Opções:
  --show            Exibe os gráficos na tela (além de salvar)
  --no-save         Não salva PNGs (apenas mostra na tela, se --show)
  --summary         Salva um CSV com diferenças vs baseline (delta e delta%)
  --summary-name    Nome do CSV de resumo (default: comparacao_vs_<baseline>.csv)

Requisitos: pandas, matplotlib, seaborn
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

REQUIRED_COLS = {"alpha", "cl", "cd", "cmy"}


def load_processed_folder(in_dir: Path) -> pd.DataFrame:
    """Carrega todos os CSVs da pasta 'in_dir' que possuam as colunas requeridas.
    Adiciona a coluna 'caso' a partir do nome do arquivo, se não existir.
    Retorna um único DataFrame concatenado e ordenado por (caso, alpha).
    """
    csvs = sorted([p for p in in_dir.iterdir() if p.suffix.lower() == ".csv"])
    if not csvs:
        raise FileNotFoundError(f"Nenhum CSV encontrado em: {in_dir}")

    dfs: List[pd.DataFrame] = []
    for p in csvs:
        try:
            df = pd.read_csv(p)
        except Exception as e:
            print(f"[WARN] Falha ao ler {p.name}: {e}")
            continue

        # Confere colunas
        if not REQUIRED_COLS.issubset(set(df.columns)):
            print(f"[WARN] Ignorando {p.name}: colunas obrigatórias ausentes. Esperado: {sorted(REQUIRED_COLS)}")
            continue

        # Tipos numéricos garantidos
        for c in ["alpha", "cl", "cd", "cmy"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["alpha", "cl", "cd", "cmy"]).copy()

        # Caso: do arquivo, se não existir coluna
        if "caso" not in df.columns:
            stem = p.stem
            if stem.endswith("_limpo"):
                stem = stem[:-6]
            df["caso"] = stem

        dfs.append(df)

    if not dfs:
        raise RuntimeError("Nenhum CSV válido com as colunas requeridas foi encontrado.")

    all_df = pd.concat(dfs, ignore_index=True)
    all_df = all_df.sort_values(["caso", "alpha"]).reset_index(drop=True)
    return all_df


def pick_baseline(df: pd.DataFrame, baseline: Optional[str]) -> str:
    casos = sorted(df["caso"].unique().tolist())
    if not casos:
        raise RuntimeError("Nenhum 'caso' encontrado no DataFrame.")
    if baseline and baseline in casos:
        return baseline
    # fallback: primeiro caso (ordem alfabética)
    if baseline and baseline not in casos:
        print(f"[WARN] Baseline '{baseline}' não encontrado. Usando '{casos[0]}' como baseline.")
    return casos[0]


def plot_comparisons(df: pd.DataFrame, out_dir: Path, save: bool = True, show: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_context("talk")

    metrics = {
        "cl": ("CL (sustentação)", "CL"),
        "cd": ("CD (arrasto total)", "CD"),
        "cmy": ("CMy (momento de arfagem)", "CMy"),
    }

    for col, (title, ylab) in metrics.items():
        plt.figure(figsize=(10, 6))
        ax = sns.lineplot(data=df, x="alpha", y=col, hue="caso", marker="o")
        ax.set_title(f"{title} vs Alpha")
        ax.set_xlabel("Alpha (deg)")
        ax.set_ylabel(ylab)
        ax.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()
        if save:
            png = out_dir / f"{col}_vs_alpha.png"
            plt.savefig(png, dpi=180)
            print(f"[PNG] salvo: {png}")
        if show:
            plt.show()
        plt.close()


def build_summary_vs_baseline(df: pd.DataFrame, baseline: str) -> pd.DataFrame:
    """Gera DataFrame com diferenças (delta e delta%) vs baseline, por alpha e caso.
    O merge é feito por 'alpha' (inner join): somente pontos de alpha comuns ao baseline e ao caso são comparados.
    """
    base = df[df["caso"] == baseline][["alpha", "cl", "cd", "cmy"]].rename(
        columns={"cl": "cl_base", "cd": "cd_base", "cmy": "cmy_base"}
    )
    others = df[df["caso"] != baseline].copy()

    merged = others.merge(base, on="alpha", how="inner")

    for m in ["cl", "cd", "cmy"]:
        merged[f"{m}_delta"] = merged[m] - merged[f"{m}_base"]
        # evitar divisão por zero
        merged[f"{m}_delta_pct"] = (merged[f"{m}_delta"] / merged[f"{m}_base"].replace(0, pd.NA)) * 100

    order_cols = [
        "caso", "alpha",
        "cl", "cl_base", "cl_delta", "cl_delta_pct",
        "cd", "cd_base", "cd_delta", "cd_delta_pct",
        "cmy", "cmy_base", "cmy_delta", "cmy_delta_pct",
    ]
    merged = merged[order_cols].sort_values(["caso", "alpha"]).reset_index(drop=True)
    return merged


def main():
    ap = argparse.ArgumentParser(description="Comparar CSVs pós-processados (alpha, cl, cd, cmy)")
    ap.add_argument("--in", dest="in_dir", default="dados_aerodinamicos_limpos", help="Pasta de entrada com CSVs limpos")
    ap.add_argument("--plots", dest="plots_dir", default="plots", help="Pasta para salvar PNGs")
    ap.add_argument("--baseline", dest="baseline", default=None, help="Nome do caso baseline (por padrão, primeiro caso em ordem alfabética)")
    ap.add_argument("--show", action="store_true", help="Exibe os gráficos na tela")
    ap.add_argument("--no-save", action="store_true", help="Não salva os PNGs dos gráficos")
    ap.add_argument("--summary", action="store_true", help="Gera CSV de diferenças vs baseline")
    ap.add_argument("--summary-name", default=None, help="Nome do CSV de resumo vs baseline (default: comparacao_vs_<baseline>.csv)")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    plots_dir = Path(args.plots_dir)

    df = load_processed_folder(in_dir)

    baseline = pick_baseline(df, args.baseline)
    print(f"Baseline: {baseline}")

    plot_comparisons(df, plots_dir, save=not args.no_save, show=args.show)

    if args.summary:
        summary_df = build_summary_vs_baseline(df, baseline)
        name = args.summary_name or f"comparacao_vs_{baseline}.csv"
        out_csv = in_dir / name
        summary_df.to_csv(out_csv, index=False)
        print(f"[CSV] resumo salvo: {out_csv} ({len(summary_df)} linhas)")

    print("Concluído.")
