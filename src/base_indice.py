"""
Definições usadas na construção da base e do índice de desempenho.

- FEATURES_POR_POSICAO: métricas e pesos do índice de cada posição (Tabela 1 do TCC).
- filtrar_amostra_minima: mantém os registros com pelo menos 450 minutos na temporada.
- normalizar_por_90_minutos: converte contagens da temporada em valores por 90 minutos.

As colunas seguem o arquivo data/raw/dados_sofascore_normalizado.csv, gerado a partir
das estatísticas por temporada do Sofascore. A coluna "xa" contém as grandes chances
criadas (bigChancesCreated), já que o Sofascore não informa assistências esperadas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES_POR_POSICAO: dict[str, dict[str, float]] = {
    "GOL": {"jogos_sem_sofrer": 0.40, "defesas": 0.35, "passes_certos_pct": 0.25},
    "ZAG": {"desarmes": 0.30, "interceptacoes": 0.25, "duelos_aereos_pct": 0.25, "cortes": 0.20},
    "LAT": {"desarmes": 0.25, "assistencias": 0.25, "key_passes": 0.25, "interceptacoes": 0.25},
    "VOL": {"desarmes": 0.30, "interceptacoes": 0.25, "passes_certos_pct": 0.25, "key_passes": 0.20},
    "MEI": {"assistencias": 0.30, "key_passes": 0.25, "passes_certos_pct": 0.25, "gols": 0.20},
    "ATA": {"gols": 0.40, "xg": 0.30, "finalizacoes": 0.15, "assistencias": 0.15},
}

CONTAGENS = ["gols", "assistencias", "finalizacoes", "desarmes", "interceptacoes", "cortes",
             "bloqueios", "xg", "xa", "key_passes", "dribles_certos", "defesas"]


def filtrar_amostra_minima(df: pd.DataFrame, min_minutos: int = 450) -> pd.DataFrame:
    """Remove registros com menos de min_minutos em campo na temporada."""
    return df[df["minutos_jogados"] >= min_minutos].copy()


def normalizar_por_90_minutos(df: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta as colunas <contagem>_p90. Jogos sem sofrer gols ficam como total da temporada."""
    fator = df["minutos_jogados"] / 90.0
    for col in CONTAGENS:
        if col in df.columns:
            df[f"{col}_p90"] = (df[col] / fator).replace([np.inf, -np.inf], np.nan)
    return df
