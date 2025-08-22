"""
FlightStream ETL em Lote → CSV

Agora com detecção automática de formato:
1) Template FlightStream (com "AOA (deg), ... CL, CDi, CDo ... CMy")
   -> cd = CDi + CDo
2) CSV simples (ex.: Alpha_deg,Beta_deg,CL,CD,Cm)
   -> cd = CD; Cm -> cmy

Saída (por arquivo): alpha, cl, cd, cmy

Uso:
  python flightstream_batch_etl.py \
      --in dados_aerodinamicos_brutos \
      --out dados_aerodinamicos_limpos \
      --concat

Use --include-csv-raw para também processar *.csv brutos.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Optional, Dict
import pandas as pd
from io import StringIO

# =========================== Utilidades ===========================

def _is_dashed(s: str) -> bool:
    s = s.strip()
    return bool(s) and set(s) == {"-"}

def _leading_zero_fix(x: object) -> str:
    """+.1234 → +0.1234; -.123 → -0.123; preserva outros tokens."""
    s = str(x).strip()
    m = re.match(r"^([+\-]?)\.(\d.*)$", s)
    return (f"{m.group(1)}0.{m.group(2)}") if m else s

def _to_float_series(sr: pd.Series) -> pd.Series:
    return (
        sr.astype(str)
          .map(_leading_zero_fix)
          .str.replace("+", "", regex=False)
          .pipe(pd.to_numeric, errors="coerce")
    )

def _normalize_token(s: str) -> str:
    """normaliza nome de coluna: minúsculo e remove tudo que não [a-z0-9]."""
    s = s.lower()
    return re.sub(r"[^a-z0-9]+", "", s)

# =========================== Detectores ===========================

def _looks_like_flightstream_template(text: str) -> bool:
    low = text.lower()
    return ("aoa" in low and "cl" in low and "cdi" in low and "cdo" in low)

def _looks_like_simple_csv_header(line: str) -> bool:
    """
    Aceita variações tipo: Alpha_deg,Beta_deg,CL,CD,Cm
    Só checa se tem vírgulas + 'alpha' e 'cl' e 'cd' na linha.
    """
    low = line.lower()
    return ("," in line and "alpha" in low and "cl" in low and "cd" in low)

# =========================== Parsers ===========================

def parse_flightstream_text(text: str) -> pd.DataFrame:
    """
    Parser para o template 'grande' do FlightStream.
    Retorna DataFrame [alpha, cl, cd, cmy] (cd = CDi + CDo).
    """
    lines = [ln.rstrip("\n") for ln in text.splitlines()]

    # 1) Localizar cabeçalho flexível (tem vírgulas, menciona AOA/alpha e CL)
    header_idx = -1
    header_line = None
    for i, ln in enumerate(lines):
        low = ln.lower()
        if "," in ln and ("aoa" in low or low.strip().startswith("alpha")) and "cl" in low:
            header_idx = i
            header_line = ln.strip()
            break
    if header_idx == -1:
        raise RuntimeError("Cabeçalho da tabela não encontrado (linha com 'AOA'/'alpha' e 'CL').")

    # 2) Início dos dados: pular traços/linhas vazias
    i = header_idx + 1
    while i < len(lines) and (not lines[i].strip() or _is_dashed(lines[i])):
        i += 1
    start_idx = i

    # 3) Fim dos dados: até próxima linha de traços ou 'Force Units:'
    j = start_idx
    while j < len(lines):
        s = lines[j].strip().lower()
        if _is_dashed(lines[j]) or s.startswith("force units"):
            break
        j += 1
    end_idx = j

    # 4) Montar bloco apenas com linhas de dados
    block_lines: List[str] = []
    for ln in lines[start_idx:end_idx]:
        s = ln.strip()
        if not s or _is_dashed(s):
            continue
        block_lines.append(s)
    if not block_lines:
        raise RuntimeError("Bloco de dados vazio sob o cabeçalho.")
    block = "\n".join(block_lines)

    # 5) Cabeçalho original + tolerância à vírgula final
    header_cols = [h.strip() for h in header_line.split(",")]

    df_raw = pd.read_csv(
        StringIO(block),
        header=None,
        sep=r"\s*,\s*",
        engine="python",
        names=header_cols + ["_extra"],  # permite coluna vazia devido à vírgula final
        usecols=list(range(len(header_cols)))  # mantém só as colunas esperadas
    )

    # 6) Correções de tokens e coerção numérica
    for c in df_raw.columns:
        df_raw[c] = _to_float_series(df_raw[c])

    # 7) Seleção e cálculo
    req = {"alpha": "AOA (deg)", "cl": "CL", "cdi": "CDi", "cdo": "CDo", "cmy": "CMy"}
    missing = [v for v in req.values() if v not in df_raw.columns]
    if missing:
        raise RuntimeError(f"Colunas ausentes no parse: {missing}")

    df = pd.DataFrame({
        "alpha": df_raw[req["alpha"]],
        "cl":    df_raw[req["cl"]],
        "cdi":   df_raw[req["cdi"]],
        "cdo":   df_raw[req["cdo"]],
        "cmy":   df_raw[req["cmy"]],
    }).dropna().reset_index(drop=True)

    df["cd"] = df["cdi"] + df["cdo"]
    return df[["alpha", "cl", "cd", "cmy"]]

def parse_simple_csv_text(text: str) -> pd.DataFrame:
    """
    Parser para CSV simples (ex.: Alpha_deg,Beta_deg,CL,CD,Cm).
    Retorna DataFrame [alpha, cl, cd, cmy] (cd = CD; Cm -> cmy).
    """
    # Lê toda a string como CSV (ignora linhas vazias)
    df = pd.read_csv(StringIO(text), comment="#")
    # Normaliza nomes de colunas
    norm_map: Dict[str, str] = {}
    for c in df.columns:
        norm_map[c] = _normalize_token(c)

    # Encontrar colunas por “tokens”
    # alpha: alpha|alphadeg|aoa|aoadeg
    alpha_col = next((c for c in df.columns if _normalize_token(c) in {"alpha", "alphadeg", "aoa", "aoadeg"}), None)
    cl_col    = next((c for c in df.columns if _normalize_token(c) in {"cl"}), None)
    cd_col    = next((c for c in df.columns if _normalize_token(c) in {"cd", "cdtotal", "cdtot"}), None)
    # cmy: cmy|cm  (se vier "Cm", usamos como cmy)
    cmy_col   = next((c for c in df.columns if _normalize_token(c) in {"cmy", "cm"}), None)

    missing = [name for name, col in {
        "alpha": alpha_col, "cl": cl_col, "cd": cd_col, "cmy": cmy_col
    }.items() if col is None]
    if missing:
        raise RuntimeError(f"Colunas ausentes no CSV simples: {missing}. Header encontrado: {df.columns.tolist()}")

    out = pd.DataFrame({
        "alpha": _to_float_series(df[alpha_col]),
        "cl":    _to_float_series(df[cl_col]),
        "cd":    _to_float_series(df[cd_col]),
        "cmy":   _to_float_series(df[cmy_col]),
    }).dropna().reset_index(drop=True)

    return out

# =========================== Router ===========================

def parse_any_report(text: str) -> pd.DataFrame:
    """
    Escolhe automaticamente o parser com base no conteúdo.
    """
    if _looks_like_flightstream_template(text):
        return parse_flightstream_text(text)

    # tenta achar uma linha de header simples (primeira não vazia)
    first_non_empty = next((ln for ln in text.splitlines() if ln.strip()), "")
    if _looks_like_simple_csv_header(first_non_empty):
        return parse_simple_csv_text(text)

    # fallback: tentar CSV simples mesmo assim
    try:
        return parse_simple_csv_text(text)
    except Exception as e_csv:
        # por fim, tentar template FS
        try:
            return parse_flightstream_text(text)
        except Exception as e_fs:
            raise RuntimeError(f"Formato não reconhecido.\nCSV erro: {e_csv}\nFS erro: {e_fs}")

# =========================== Lote (CLI) ===========================

def processar_arquivo(input_path: Path, out_dir: Path, float_format: str = "%.6f") -> Path | None:
    try:
        text = input_path.read_text(encoding="utf-8", errors="ignore")
        df = parse_any_report(text)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{input_path.stem}_limpo.csv"
        df.to_csv(out_path, index=False, float_format=float_format)
        print(f"  ✔ {input_path.name} → {out_path.name} ({len(df)} linhas)")
        return out_path
    except Exception as e:
        print(f"  ✖ {input_path.name}: {e}")
        return None

def main():
    ap = argparse.ArgumentParser(description="ETL em lote de relatórios FlightStream/CSV → CSV (alpha, cl, cd, cmy)")
    ap.add_argument("--in", dest="in_dir", default="dados_aerodinamicos_brutos", help="Pasta de entrada (.txt e/ou .csv)")
    ap.add_argument("--out", dest="out_dir", default="dados_aerodinamicos_limpos", help="Pasta de saída para CSVs limpos")
    ap.add_argument("--include-csv-raw", action="store_true", help="(Mantido para retrocompatibilidade; agora .csv já é aceito)")
    ap.add_argument("--concat", action="store_true", help="Gerar um CSV concatenado com todos os arquivos válidos")
    ap.add_argument("--concat-name", default="aero_concat.csv", help="Nome do CSV concatenado dentro da pasta de saída")
    ap.add_argument("--float-format", default="%.6f", help="Formato numérico no CSV de saída (default: %.6f)")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)

    if not in_dir.exists():
        print(f"Pasta de entrada não existe: {in_dir.resolve()}")
        return

    exts = [".txt", ".csv"]  # agora sempre aceitamos .csv também
    arquivos = [p for p in sorted(in_dir.iterdir()) if p.suffix.lower() in exts]
    if not arquivos:
        print("Nenhum arquivo compatível encontrado na pasta de entrada.")
        return

    print(f"Processando {len(arquivos)} arquivo(s) de '{in_dir}' para '{out_dir}'...")
    out_paths: List[Path] = []

    for p in arquivos:
        out_p = processar_arquivo(p, out_dir, float_format=args.float_format)
        if out_p is not None:
            out_paths.append(out_p)

    if args.concat and out_paths:
        print("Gerando CSV concatenado...")
        dfs = []
        for csv_p in out_paths:
            try:
                df_i = pd.read_csv(csv_p)
                # cria 'caso' com base no nome do arquivo (sem _limpo)
                stem = csv_p.stem
                if stem.endswith("_limpo"):
                    stem = stem[:-6]
                df_i["caso"] = stem
                dfs.append(df_i)
            except Exception as e:
                print(f"  (concat) Ignorando {csv_p.name}: {e}")
        if dfs:
            df_all = pd.concat(dfs, ignore_index=True)
            concat_path = out_dir / args.concat_name
            df_all.to_csv(concat_path, index=False, float_format=args.float_format)
            print(f"  ✔ Concatenado salvo em: {concat_path.name} ({len(df_all)} linhas)")
        else:
            print("  Nenhum CSV válido para concatenar.")

    print("Concluído.")
