"""
Revisão pós-banca (dez/2026). Refaz as análises do TCC com as mudanças pedidas
no parecer da orientadora, sem alterar nenhum resultado anterior:

  1) a variável bloqueios sai do conjunto de atributos (imputada em 94% dos
     registros);
  2) a imputação dos valores ausentes passa a ser estimada apenas no treino,
     dentro de um Pipeline, de modo que em cada partição da validação cruzada
     as medianas também vêm só da parte de treino. Após o filtro de 450
     minutos, o único atributo com ausentes é o expected goals (1.939 registros);
  3) a variável-alvo deixa de usar valores imputados. Quando o expected goals
     está ausente, o índice do atacante é calculado com as métricas
     disponíveis, com os pesos renormalizados para somar um.

Também inclui testes complementares feitos na revisão: variável-alvo calculada só
no treino, importância por permutação do Gradient Boosting, kappa ponderado das
previsões e regressão do índice contínuo seguida do corte pelos tercis.

Entrada: data/raw/dados_sofascore_normalizado.csv (estatísticas por temporada do Sofascore)
Saídas: results_revisao_banca/tables/*.csv, results_revisao_banca/figures/*.png,
        results_revisao_banca/RESUMO_REVISAO_BANCA.md e resultados.json
"""
from __future__ import annotations

import glob
import importlib.util
import json
import logging
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent.parent
OUT = BASE / ("results_revisao_banca_teste" if os.environ.get("QUICK") else "results_revisao_banca")
TAB, FIG = OUT / "tables", OUT / "figures"
for d in (TAB, FIG):
    d.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("base_indice", Path(__file__).resolve().parent / "base_indice.py")
m02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m02)
logging.getLogger().setLevel(logging.WARNING)

SEED = 42
QUICK = bool(os.environ.get("QUICK"))      # teste rápido do script, não usar nos resultados
PESOS = m02.FEATURES_POR_POSICAO
POS = ["GOL", "ZAG", "LAT", "VOL", "MEI", "ATA"]
ORDEM = ["baixo", "medio", "alto"]
MAPA = {"alto": 0, "baixo": 1, "medio": 2}          # codificação do script 03 (ordem alfabética)
INV = {v: k for k, v in MAPA.items()}
STATS = ["gols_p90", "assistencias_p90", "finalizacoes_p90", "desarmes_p90", "interceptacoes_p90",
         "cortes_p90", "xg_p90", "xa_p90", "key_passes_p90", "dribles_certos_p90", "defesas_p90",
         "passes_certos_pct", "duelos_aereos_pct"]       # sem bloqueios_p90
NOMES = {"gols_p90": "gols", "assistencias_p90": "assistências", "finalizacoes_p90": "finalizações",
         "desarmes_p90": "desarmes", "interceptacoes_p90": "interceptações", "cortes_p90": "cortes",
         "xg_p90": "expected goals", "xa_p90": "grandes chances criadas", "key_passes_p90": "passes-chave",
         "dribles_certos_p90": "dribles", "defesas_p90": "defesas", "passes_certos_pct": "acerto de passes",
         "duelos_aereos_pct": "duelos aéreos", "bloqueios_p90": "bloqueios"}
R: dict = {}                      # todos os números, para o JSON final
md: list[str] = ["# Revisão pós-banca: resultados com a configuração revisada\n"]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ============================================================ base e variável-alvo
def construir_alvo(df: pd.DataFrame, pesos: dict) -> pd.DataFrame:
    """Índice por posição (eq. 1 e 2 do TCC) só com valores observados.
    Métrica ausente não entra na soma e os pesos das demais são renormalizados."""
    df = df.copy()
    df["indice_desempenho"] = np.nan
    for pos, w in pesos.items():
        m = df.posicao == pos
        cols = {(f"{k}_p90" if f"{k}_p90" in df.columns else k): v for k, v in w.items()}
        sub = df.loc[m, list(cols)].astype(float)
        z = (sub - sub.mean()) / sub.std(ddof=0).replace(0, 1)          # média e dp só dos observados
        W = np.array(list(cols.values()), dtype=float)
        obs = z.notna().values
        num = np.where(obs, z.fillna(0).values * W, 0).sum(axis=1)
        den = (obs * W).sum(axis=1)
        df.loc[m, "indice_desempenho"] = num / den
    df["classe_desempenho"] = df.groupby("posicao")["indice_desempenho"].transform(
        lambda s: pd.qcut(s, 3, labels=ORDEM, duplicates="drop")).astype(str)
    return df


def base_revisada(raw: pd.DataFrame, pesos: dict | None = None) -> pd.DataFrame:
    df = m02.filtrar_amostra_minima(raw.copy())       # >= 450 minutos, sem imputação prévia
    df = m02.normalizar_por_90_minutos(df)
    df["xg_ausente"] = df.xg.isna()
    df["regiao"] = np.where(df.competicao == "Brasileirao", "Brasil", "Europa")
    return construir_alvo(df, pesos or PESOS)


def matriz_X(df, competicao=True, extras=()):
    X = df[STATS + list(extras)].astype(float)
    partes = [X, pd.get_dummies(df.posicao, prefix="posicao").astype(float)]
    if competicao:
        partes.append(pd.get_dummies(df.competicao, prefix="competicao").astype(float))
    return pd.concat(partes, axis=1)


# ============================================================ imputação dentro do Pipeline
class ImputadorPosicao(BaseEstimator, TransformerMixin):
    """Preenche ausentes pela mediana da posição, estimada só nos dados de ajuste (treino)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.cols_pos_ = [c for c in X.columns if str(c).startswith("posicao_")]
        self.cols_num_ = [c for c in X.columns if not str(c).startswith(("posicao_", "competicao_"))]
        g = self._grupo(X)
        self.med_pos_ = X[self.cols_num_].groupby(g).median()
        self.med_geral_ = X[self.cols_num_].median()
        return self

    def _grupo(self, X):
        if self.cols_pos_:
            return X[self.cols_pos_].idxmax(axis=1)
        return pd.Series("todas", index=X.index)

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        g = self._grupo(X)
        for c in self.cols_num_:
            falta = X[c].isna()
            if falta.any():
                X.loc[falta, c] = g[falta].map(self.med_pos_[c]).fillna(self.med_geral_[c]).values
        return X


def pipe(modelo, escala=False):
    passos = [("imp", ImputadorPosicao())]
    if escala:
        passos.append(("esc", StandardScaler()))
    return Pipeline(passos + [("mod", modelo)])


def xgb(n=400, d=5, lr=.1):
    return XGBClassifier(n_estimators=n, max_depth=d, learning_rate=lr, tree_method="hist",
                         n_jobs=-1, random_state=SEED, eval_metric="mlogloss")


def gb_fixo(params):
    return pipe(xgb(params["mod__n_estimators"], params["mod__max_depth"], params["mod__learning_rate"]))


def prever_gb(modelo, X):
    return pd.Series(modelo.predict(X)).map(INV).values


# ============================================================ treino e avaliação (Tabelas 4 e 5)
def treinar_tres(Xtr, ytr):
    log("  Regressão Logística")
    lr = pipe(LogisticRegression(max_iter=2000, random_state=SEED), escala=True).fit(Xtr, ytr)
    log("  Random Forest (busca em grade)")
    rf = GridSearchCV(pipe(RandomForestClassifier(random_state=SEED, n_jobs=-1)),
                      {"mod__n_estimators": [400], "mod__max_depth": [None], "mod__min_samples_leaf": [1]} if QUICK else
                      {"mod__n_estimators": [200, 400], "mod__max_depth": [None, 8, 12],
                       "mod__min_samples_leaf": [1, 3]}, scoring="f1_macro", cv=5, n_jobs=1).fit(Xtr, ytr)
    log("  XGBoost (busca em grade)")
    grade = ({"mod__n_estimators": [400], "mod__max_depth": [5], "mod__learning_rate": [.1]} if QUICK else
             {"mod__n_estimators": [200, 400], "mod__max_depth": [3, 5], "mod__learning_rate": [.05, .1]})
    gb = GridSearchCV(pipe(xgb()), grade,
                      scoring="f1_macro", cv=5, n_jobs=1).fit(Xtr, ytr.map(MAPA))
    return {"Regressao_Logistica": lr, "Random_Forest": rf, "Gradient_Boosting": gb}


def predizer(modelos, Xte):
    out = {}
    for k, m in modelos.items():
        out[k] = prever_gb(m, Xte) if k == "Gradient_Boosting" else np.asarray(m.predict(Xte))
    return out


def bootstrap_atletas(pred, yv, jog, rng, B=50 if QUICK else 2000, dif=("Gradient_Boosting", "Random_Forest")):
    unicos = np.unique(jog); grupos = {j: np.where(jog == j)[0] for j in unicos}
    ok = {k: (v == yv).astype(int) for k, v in pred.items()}
    acc = {k: [] for k in pred}; d = []
    for _ in range(B):
        idx = np.concatenate([grupos[j] for j in rng.choice(unicos, len(unicos), replace=True)])
        for k in pred:
            acc[k].append(ok[k][idx].mean())
        if dif[0] in ok and dif[1] in ok:
            d.append(ok[dif[0]][idx].mean() - ok[dif[1]][idx].mean())
    ic = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in acc.items()}
    icd = (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) if d else None
    return ic, icd, len(unicos)


def avaliacao_principal(df):
    log("Modelagem principal")
    X, y, jog = matriz_X(df), df.classe_desempenho, df.jogador_id
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=SEED, stratify=y)
    modelos = treinar_tres(Xtr, ytr)
    pred = predizer(modelos, Xte); yv = yte.values
    ic, icd, n_atl = bootstrap_atletas(pred, yv, jog.loc[Xte.index].values, np.random.default_rng(SEED))
    lin = []
    for k, p in pred.items():
        lin.append({"modelo": k, "acuracia": accuracy_score(yv, p), "ic95_inf": ic[k][0], "ic95_sup": ic[k][1],
                    "precisao": precision_score(yv, p, average="macro"), "recall": recall_score(yv, p, average="macro"),
                    "f1_macro": f1_score(yv, p, average="macro"),
                    "kappa_ponderado": cohen_kappa_score(pd.Series(yv).map(ORDEM.index), pd.Series(p).map(ORDEM.index),
                                                         weights="quadratic")})
    t = pd.DataFrame(lin).round(3)
    t.to_csv(TAB / "tabela4_modelos.csv", index=False, encoding="utf-8-sig")
    dif = float((pred["Gradient_Boosting"] == yv).mean() - (pred["Random_Forest"] == yv).mean())
    best = {"Random_Forest": modelos["Random_Forest"].best_params_, "Gradient_Boosting": modelos["Gradient_Boosting"].best_params_}
    cm = pd.DataFrame(confusion_matrix(yv, pred["Gradient_Boosting"], labels=ORDEM), index=ORDEM, columns=ORDEM)
    cm.to_csv(TAB / "tabela5_matriz_confusao_gb.csv", encoding="utf-8-sig")
    erros = int(cm.values.sum() - np.trace(cm.values)); extremos = int(cm.loc["baixo", "alto"] + cm.loc["alto", "baixo"])
    rec = dict(zip(ORDEM, (np.diag(cm.values) / cm.values.sum(axis=1)).round(3).tolist()))
    pos = Xte[[f"posicao_{p}" for p in POS]].idxmax(axis=1).str.replace("posicao_", "").values
    ok = pred["Gradient_Boosting"] == yv
    tp = pd.DataFrame({"posicao": pos, "ok": ok}).groupby("posicao").ok.agg(n="size", acuracia="mean").reindex(POS).round(3)
    tp.to_csv(TAB / "acuracia_gb_por_posicao.csv", encoding="utf-8-sig")
    R["modelos"] = {"treino": len(Xtr), "teste": len(Xte), "atletas_teste": n_atl, "n_atributos": X.shape[1],
                    "tabela4": t.to_dict("records"), "dif_gb_rf": round(dif, 4), "ic_dif": [round(v, 4) for v in icd],
                    "melhores_parametros": {k: {kk: (None if vv is None else vv) for kk, vv in v.items()} for k, v in best.items()},
                    "matriz_confusao": cm.to_dict(), "erros": erros, "extremos": extremos, "recall_classe": rec,
                    "acuracia_por_posicao": tp.acuracia.to_dict()}
    md.append(f"## Modelos (treino {len(Xtr)}, teste {len(Xte)}, {X.shape[1]} atributos)\n\n" + t.to_markdown(index=False) +
              f"\n\nDiferença GB-RF {dif:.4f}, IC {icd}. Melhores parâmetros: {best}\n\nMatriz de confusão GB:\n\n" +
              cm.to_markdown() + f"\n\nErros {erros}; extremos {extremos}; recall {rec}\n\nPor posição:\n\n" + tp.to_markdown() + "\n")
    return modelos, best["Gradient_Boosting"], (Xtr, Xte, ytr, yte)


# ============================================================ validação agrupada
def agrupada(df, params):
    log("Validação agrupada por jogador")
    X, y, g = matriz_X(df), df.classe_desempenho.map(MAPA), df.jogador_id
    accs, f1s = [], []
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        p = gb_fixo(params).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
        accs.append(accuracy_score(y.iloc[te], p)); f1s.append(f1_score(y.iloc[te], p, average="macro"))
    R["agrupada"] = {"acuracias": np.round(accs, 4).tolist(), "media": round(float(np.mean(accs)), 4),
                     "dp": round(float(np.std(accs, ddof=1)), 4), "f1_media": round(float(np.mean(f1s)), 4)}
    md.append(f"## Validação agrupada (GroupKFold 5)\n\n{R['agrupada']}\n")


# ============================================================ robustez (antigo parágrafo da p. 8)
def robustez(df, params, split):
    log("Testes de robustez")
    Xtr, Xte, ytr, yte = split
    def acc_em(Xa, Xb, ya=ytr, yb=yte):
        p = prever_gb(gb_fixo(params).fit(Xa, ya.map(MAPA)), Xb)
        return round(accuracy_score(yb, p), 4)
    lin = [{"cenario": "Configuração revisada (sem bloqueios, imputação no treino)", "n": len(df), "acuracia": acc_em(Xtr, Xte)}]
    Xb = matriz_X(df, extras=["bloqueios_p90"])
    lin.append({"cenario": "Com bloqueios (imputação no treino)", "n": len(df), "acuracia": acc_em(Xb.loc[Xtr.index], Xb.loc[Xte.index])})
    lin.append({"cenario": "Sem a variável expected goals", "n": len(df),
                "acuracia": acc_em(Xtr.drop(columns="xg_p90"), Xte.drop(columns="xg_p90"))})
    # imputação na base completa (procedimento anterior), mantendo o resto igual
    Xc = matriz_X(df)
    med = df.groupby("posicao").xg_p90.transform("median")
    Xc["xg_p90"] = Xc.xg_p90.fillna(med)
    lin.append({"cenario": "Medianas da base completa (procedimento anterior)", "n": len(df),
                "acuracia": acc_em(Xc.loc[Xtr.index], Xc.loc[Xte.index])})
    # sem os registros com xG ausente (novo sorteio 75/25 nesse subconjunto)
    sub = df[~df.xg_ausente]
    Xs, ys = matriz_X(sub), sub.classe_desempenho
    a, b, ya, yb = train_test_split(Xs, ys, test_size=.25, random_state=SEED, stratify=ys)
    lin.append({"cenario": "Sem os registros com expected goals ausente", "n": len(sub), "acuracia": acc_em(a, b, ya, yb)})
    # variável-alvo com médias, desvios e tercis calculados só no treino
    y2 = alvo_so_treino(df, Xtr.index)
    lin.append({"cenario": "Variável-alvo calculada só com o treino", "n": len(df),
                "acuracia": acc_em(Xtr, Xte, y2.loc[Xtr.index], y2.loc[Xte.index]),
                "rotulos_teste_mudaram_pct": round(float((y2.loc[Xte.index] != yte).mean() * 100), 2)})
    t = pd.DataFrame(lin); t.to_csv(TAB / "robustez_imputacao.csv", index=False, encoding="utf-8-sig")
    R["robustez"] = t.to_dict("records")
    disp = df.bloqueios.notna()
    R["ausentes"] = {"xg": int(df.xg_ausente.sum()), "xg_europa_2122": int((df.xg_ausente & (df.temporada == "2021-2022") & (df.regiao == "Europa")).sum()),
                     "bloqueios_disponiveis": int(disp.sum()), "bloqueios_pct_ausente": round(float((~disp).mean() * 100), 1),
                     "xg_ausente_atacantes": int((df.xg_ausente & (df.posicao == "ATA")).sum())}
    md.append("## Robustez\n\n" + t.to_markdown(index=False) + f"\n\nAusentes: {R['ausentes']}\n")


def alvo_so_treino(df, idx_tr):
    """Mesma regra do índice, com média, desvio padrão e tercis estimados só no treino."""
    ind = pd.Series(np.nan, index=df.index); cl = pd.Series("", index=df.index, dtype=object)
    for pos, w in PESOS.items():
        m = df.posicao == pos
        cols = {(f"{k}_p90" if f"{k}_p90" in df.columns else k): v for k, v in w.items()}
        sub = df.loc[m, list(cols)].astype(float)
        tr = sub.loc[sub.index.intersection(idx_tr)]
        z = (sub - tr.mean()) / tr.std(ddof=0).replace(0, 1)
        W = np.array(list(cols.values()), dtype=float); obs = z.notna().values
        ind.loc[m] = np.where(obs, z.fillna(0).values * W, 0).sum(axis=1) / (obs * W).sum(axis=1)
        c1, c2 = ind.loc[m & df.index.isin(idx_tr)].quantile([1 / 3, 2 / 3]).values
        cl.loc[m] = np.where(ind.loc[m] < c1, "baixo", np.where(ind.loc[m] < c2, "medio", "alto"))
    return cl


# ============================================================ sensibilidade aos pesos (Tabela 3)
def concordancia(a_df, b_df):
    a = a_df.classe_desempenho.map(ORDEM.index); b = b_df.classe_desempenho.map(ORDEM.index)
    return ((a == b).mean() * 100, cohen_kappa_score(a, b, weights="quadratic"),
            stats.spearmanr(a_df.indice_desempenho, b_df.indice_desempenho)[0])


def sensibilidade(raw, base, params):
    log("Sensibilidade aos pesos")
    rng = np.random.default_rng(SEED)
    iguais = {p: {k: 1 / len(w) for k in w} for p, w in PESOS.items()}
    alt = base_revisada(raw, iguais)
    c, k, r = concordancia(base, alt)
    X, y = matriz_X(alt), alt.classe_desempenho
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=SEED, stratify=y)
    acc_ig = accuracy_score(yte, prever_gb(gb_fixo(params).fit(Xtr, ytr.map(MAPA)), Xte))
    lin = [{"cenario": "Pesos iguais", "mesma_classe_pct": c, "kappa": k, "spearman": r}]
    sims = []
    for _ in range(5 if QUICK else 1000):
        pert = {}
        for p, w in PESOS.items():
            v = np.array(list(w.values())) * rng.uniform(.5, 1.5, len(w))
            pert[p] = dict(zip(w.keys(), v / v.sum()))
        sims.append(concordancia(base, base_revisada(raw, pert)))
    s = np.array(sims)
    lin.append({"cenario": "Pesos sorteados, média", "mesma_classe_pct": s[:, 0].mean(), "kappa": s[:, 1].mean(), "spearman": s[:, 2].mean()})
    lin.append({"cenario": "Pesos sorteados, 5% piores", "mesma_classe_pct": np.percentile(s[:, 0], 5),
                "kappa": np.percentile(s[:, 1], 5), "spearman": np.percentile(s[:, 2], 5)})
    t = pd.DataFrame(lin); t["mesma_classe_pct"] = t.mesma_classe_pct.round(1); t[["kappa", "spearman"]] = t[["kappa", "spearman"]].round(3)
    t.to_csv(TAB / "tabela3_sensibilidade.csv", index=False, encoding="utf-8-sig")
    loo = []
    for p, w in PESOS.items():
        for met in w:
            resto = {kk: vv for kk, vv in w.items() if kk != met}
            pes = dict(PESOS); pes[p] = {kk: vv / sum(resto.values()) for kk, vv in resto.items()}
            alt = base_revisada(raw, pes)
            c2, k2, _ = concordancia(base[base.posicao == p], alt[alt.posicao == p])
            loo.append({"posicao": p, "metrica_retirada": met, "mesma_classe_pct": round(c2, 1), "kappa": round(k2, 3)})
    t2 = pd.DataFrame(loo); t2.to_csv(TAB / "sensibilidade_retirada_metrica.csv", index=False, encoding="utf-8-sig")
    R["sensibilidade"] = {"tabela3": t.to_dict("records"), "acuracia_gb_pesos_iguais": round(acc_ig, 4),
                          "retirada": t2.to_dict("records")}
    md.append("## Sensibilidade\n\n" + t.to_markdown(index=False) + f"\n\nGB com pesos iguais: {acc_ig:.4f}\n\n" + t2.to_markdown(index=False) + "\n")


# ============================================================ importância por posição (Tabela 6)
def importancia_permutacao(df, gb, split):
    log("Importância por permutação (Gradient Boosting, conjunto de teste)")
    _, Xte, _, yte = split
    pos_te = df.posicao.loc[Xte.index]
    lin, top = [], {}
    for p in POS:
        m = (pos_te == p).values
        r = permutation_importance(gb, Xte[m], yte[m].map(MAPA), n_repeats=10, random_state=SEED, scoring="accuracy")
        s = pd.Series(r.importances_mean, index=Xte.columns)[STATS].sort_values(ascending=False)
        top[p] = [(NOMES[c], round(float(v), 3)) for c, v in s.head(3).items()]
        for c, v in s.items():
            lin.append({"posicao": p, "variavel": NOMES[c], "queda_acuracia": round(float(v), 4), "n_teste": int(m.sum())})
    pd.DataFrame(lin).to_csv(TAB / "importancia_permutacao_gb.csv", index=False, encoding="utf-8-sig")
    R["importancia_permutacao_top3"] = top
    md.append("## Importância por permutação do Gradient Boosting (top 3, teste)\n\n" + "\n".join(f"- {p}: {v}" for p, v in top.items()) + "\n")


def regressao_indice(df, params, split):
    log("Regressão do índice contínuo + corte pelos tercis")
    Xtr, Xte, _, yte = split
    reg = pipe(XGBRegressor(n_estimators=params["mod__n_estimators"], max_depth=params["mod__max_depth"],
                            learning_rate=params["mod__learning_rate"], tree_method="hist", n_jobs=-1, random_state=SEED))
    reg.fit(Xtr, df.indice_desempenho.loc[Xtr.index])
    prev = pd.Series(reg.predict(Xte), index=Xte.index)
    real = df.indice_desempenho.loc[Xte.index]
    cortes = df.groupby("posicao").indice_desempenho.quantile([1 / 3, 2 / 3]).unstack()
    pos = df.posicao.loc[Xte.index]
    cl = np.where(prev < pos.map(cortes[1 / 3]), "baixo", np.where(prev < pos.map(cortes[2 / 3]), "medio", "alto"))
    yv = yte.values
    R["regressao_indice"] = {
        "acuracia": round(accuracy_score(yv, cl), 4),
        "kappa_ponderado": round(cohen_kappa_score(pd.Series(yv).map(ORDEM.index), pd.Series(cl).map(ORDEM.index), weights="quadratic"), 3),
        "extremos": int(((yv == "baixo") & (cl == "alto")).sum() + ((yv == "alto") & (cl == "baixo")).sum()),
        "r2": round(float(1 - ((prev - real) ** 2).sum() / ((real - real.mean()) ** 2).sum()), 3)}
    md.append(f"## Regressão do índice + tercis\n\n{R['regressao_indice']}\n")


def importancia(df, split):
    log("Importância por posição (Random Forest, conjunto de treino)")
    tr_idx = split[0].index
    lin, top = [], {}
    for p in POS:
        sub = df.loc[tr_idx][lambda d: d.posicao == p]
        X = sub[STATS].astype(float)
        m = pipe(RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1)).fit(X, sub.classe_desempenho)
        imp = pd.Series(m.named_steps["mod"].feature_importances_, index=X.columns).sort_values(ascending=False)
        top[p] = [(NOMES[c], round(float(v), 3)) for c, v in imp.head(5).items()]
        for c, v in imp.items():
            lin.append({"posicao": p, "variavel": NOMES[c], "importancia": round(float(v), 4), "n_treino": len(sub)})
    pd.DataFrame(lin).to_csv(TAB / "tabela6_importancia.csv", index=False, encoding="utf-8-sig")
    R["importancia_top5"] = top
    md.append("## Importância (top 5)\n\n" + "\n".join(f"- {p}: {v}" for p, v in top.items()) + "\n")


# ============================================================ Brasil x Europa
PERFIL = ["gols_p90", "assistencias_p90", "finalizacoes_p90", "xg_p90", "key_passes_p90", "desarmes_p90",
          "interceptacoes_p90", "cortes_p90", "passes_certos_pct", "duelos_aereos_pct", "dribles_certos_p90"]


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)


def perfis(df):
    log("Perfis Brasil x Europa")
    def tabela(d):
        lin = []
        for c in PERFIL:
            a = d.loc[d.regiao == "Brasil", c].dropna(); b = d.loc[d.regiao == "Europa", c].dropna()
            lin.append({"metrica": NOMES[c], "media_BR": a.mean(), "media_EU": b.mean(), "d": cohen_d(a, b),
                        "p_welch": stats.ttest_ind(a, b, equal_var=False).pvalue, "n_BR": len(a), "n_EU": len(b)})
        return pd.DataFrame(lin)
    t = tabela(df)
    um = df.sample(frac=1, random_state=SEED).groupby("jogador_id").head(1)
    t1 = tabela(um)
    t.round(4).to_csv(TAB / "perfil_brasil_europa.csv", index=False, encoding="utf-8-sig")
    t1.round(4).to_csv(TAB / "perfil_brasil_europa_um_registro.csv", index=False, encoding="utf-8-sig")
    R["perfis"] = {"d_min": round(float(t.d.min()), 2), "d_max": round(float(t.d.max()), 2),
                   "n_signif": int((t.p_welch < .05).sum()), "d_min_um": round(float(t1.d.min()), 2),
                   "d_max_um": round(float(t1.d.max()), 2), "n_signif_um": int((t1.p_welch < .05).sum()), "n_metricas": len(t)}
    md.append("## Perfis Brasil x Europa (valores observados)\n\n" + t.round(3).to_markdown(index=False) +
              "\n\nUm registro por atleta:\n\n" + t1.round(3).to_markdown(index=False) + "\n")


def finalizacao(df):
    log("Finalização (Tabela 7)")
    raws = pd.concat([pd.read_csv(f) for f in glob.glob(str(BASE / "data/raw/sofascore/sofascore_*.csv"))])
    raws["jogador_id"] = "SOFA-" + raws.player_id.astype(str)
    m = df.merge(raws[["jogador_id", "competicao", "temporada", "goalConversionPercentage", "bigChancesMissed"]],
                 on=["jogador_id", "competicao", "temporada"], how="left")
    m["grandes_chances_perdidas_p90"] = m.bigChancesMissed / (m.minutos_jogados / 90)
    m["xg_por_finalizacao"] = m.xg / m.finalizacoes
    m["gols_menos_xg_p90"] = m.gols_p90 - m.xg_p90
    alvo = m[m.posicao.isin(["ATA", "MEI"]) & (m.finalizacoes >= 10) & ~m.xg_ausente & m.temporada.isin(["2022-2023", "2023-2024"])]
    cols = [("goalConversionPercentage", "Conversão de finalizações (%)"), ("gols_p90", "Gols por 90 min"),
            ("grandes_chances_perdidas_p90", "Grandes chances perdidas por 90 min"), ("xg_p90", "Expected goals por 90 min"),
            ("xg_por_finalizacao", "Expected goals por finalização"), ("gols_menos_xg_p90", "Gols menos expected goals por 90 min"),
            ("finalizacoes_p90", "Finalizações por 90 min")]
    atl = alvo.groupby(["jogador_id", "regiao"])[[c for c, _ in cols]].mean().reset_index()
    lin = []
    for c, rot in cols:
        a = atl.loc[atl.regiao == "Brasil", c].dropna(); b = atl.loc[atl.regiao == "Europa", c].dropna()
        lin.append({"indicador": rot, "media_BR": a.mean(), "media_EU": b.mean(), "mediana_BR": a.median(), "mediana_EU": b.median(),
                    "d": cohen_d(a, b), "p_welch": stats.ttest_ind(a, b, equal_var=False).pvalue,
                    "p_mannwhitney": stats.mannwhitneyu(a, b).pvalue, "n_BR": len(a), "n_EU": len(b)})
    t = pd.DataFrame(lin); t.to_csv(TAB / "tabela7_finalizacao.csv", index=False, encoding="utf-8-sig")
    # xG por 90 com todas as temporadas e só valores observados (antiga frase sobre imputação)
    tudo = m[m.posicao.isin(["ATA", "MEI"]) & (m.finalizacoes >= 10) & ~m.xg_ausente]
    R["finalizacao"] = {"tabela": t.round(4).to_dict("records"),
                        "atletas": atl.regiao.value_counts().to_dict(),
                        "xg_p90_todas_temporadas_media": tudo.groupby("regiao").xg_p90.mean().round(3).to_dict()}
    md.append("## Tabela 7\n\n" + t.round(4).to_markdown(index=False) + f"\n\n{R['finalizacao']['atletas']}\n")


def transferencia(df, params):
    log("Transferência Brasil <-> Europa")
    X = matriz_X(df, competicao=False); y = df.classe_desempenho.map(MAPA)
    br, eu = np.where(df.regiao == "Brasil")[0], np.where(df.regiao == "Europa")[0]
    def acc(tr, te):
        return accuracy_score(y.iloc[te], gb_fixo(params).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te]))
    res = {"Europa->Brasil": acc(eu, br), "Brasil->Europa": acc(br, eu)}
    for nome, idx in (("Europa", eu), ("Brasil", br)):
        a, b = train_test_split(idx, test_size=.25, random_state=SEED, stratify=y.iloc[idx])
        res[f"{nome}->{nome} (holdout)"] = acc(a, b)
    subs = [acc(np.random.default_rng(s).choice(eu, len(br), replace=False), br) for s in range(3 if QUICK else 30)]
    res["Europa (subamostras)->Brasil, média"] = float(np.mean(subs))
    res["subamostras_min"], res["subamostras_max"] = float(min(subs)), float(max(subs))
    R["transferencia"] = {k: round(v, 4) for k, v in res.items()}
    pd.Series(R["transferencia"]).to_csv(TAB / "transferencia.csv", encoding="utf-8-sig")
    md.append(f"## Transferência\n\n{R['transferencia']}\n")


def por_liga(df):
    t = pd.crosstab(df.competicao, df.classe_desempenho, normalize="index").mul(100)[ORDEM].round(1)
    chi2, pv, _, _ = stats.chi2_contingency(pd.crosstab(df.competicao, df.classe_desempenho))
    um = df.sample(frac=1, random_state=SEED).groupby("jogador_id").head(1)
    chi2u, pvu, _, _ = stats.chi2_contingency(pd.crosstab(um.competicao, um.classe_desempenho))
    t.to_csv(TAB / "classes_por_liga.csv", encoding="utf-8-sig")
    R["por_liga"] = {"pct_alto": t.alto.to_dict(), "p": pv, "chi2": chi2, "p_um_registro": pvu, "atletas": len(um)}
    md.append("## Classes por liga (%)\n\n" + t.to_markdown() + f"\n\nqui2 {chi2:.1f} p {pv:.2e}; um registro: p {pvu:.2e}\n")


# ============================================================ estabilidade (Tabela 8)
def estabilidade(df):
    log("Estabilidade temporal")
    ordem = {"2021-2022": 0, "2022-2023": 1, "2023-2024": 2}
    d = df[["jogador_id", "temporada", "posicao", "classe_desempenho"]].copy(); d["t"] = d.temporada.map(ordem)
    nx = d[["jogador_id", "t", "classe_desempenho"]].copy(); nx["t"] -= 1
    p = d.merge(nx, on=["jogador_id", "t"], suffixes=("", "_seg"))
    cod = {c: i for i, c in enumerate(ORDEM)}
    def medidas(q):
        obs = (q.classe_desempenho == q.classe_desempenho_seg).mean()
        m1 = q.classe_desempenho.value_counts(normalize=True); m2 = q.classe_desempenho_seg.value_counts(normalize=True)
        esp = sum(m1[c] * m2.get(c, 0) for c in m1.index)
        k = cohen_kappa_score(q.classe_desempenho.map(cod), q.classe_desempenho_seg.map(cod), weights="quadratic")
        chi2, pv, _, _ = stats.chi2_contingency(pd.crosstab(q.classe_desempenho, q.classe_desempenho_seg))
        return {"pares": len(q), "atletas": q.jogador_id.nunique(), "concordancia": round(obs * 100, 1),
                "acaso": round(esp * 100, 1), "kappa": round(k, 3), "p": pv}
    um = p.sort_values("t").groupby("jogador_id").head(1)
    trans = pd.crosstab(p.classe_desempenho, p.classe_desempenho_seg, normalize="index").mul(100).round(1).reindex(index=ORDEM, columns=ORDEM)
    trans.to_csv(TAB / "tabela8_transicao.csv", encoding="utf-8-sig")
    pp = p.assign(ig=p.classe_desempenho == p.classe_desempenho_seg).groupby("posicao").ig.mean().mul(100).round(1)
    R["estabilidade"] = {"todos": medidas(p), "um_par": medidas(um), "transicao": trans.to_dict("index"), "por_posicao": pp.to_dict()}
    md.append(f"## Estabilidade\n\n{R['estabilidade']['todos']}\n\nUm par: {R['estabilidade']['um_par']}\n\n" + trans.to_markdown() +
              f"\n\nPor posição: {pp.to_dict()}\n")


# ============================================================ nota do Sofascore (Figura 1)
def alvo_rating(df, acc_indice):
    log("Experimento com a nota do Sofascore")
    d = df.copy()
    d["rating_sofascore"] = pd.to_numeric(d.rating_sofascore, errors="coerce")
    d.loc[d.rating_sofascore <= 0, "rating_sofascore"] = np.nan
    d = d.dropna(subset=["rating_sofascore"])
    d["classe_desempenho"] = d.groupby("posicao").rating_sofascore.transform(
        lambda s: pd.qcut(s, 3, labels=ORDEM, duplicates="drop")).astype(str)
    X, y = matriz_X(d), d.classe_desempenho
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=SEED, stratify=y)
    modelos = treinar_tres(Xtr, ytr)
    pred = predizer(modelos, Xte); yv = yte.values
    ic, icd, _ = bootstrap_atletas(pred, yv, d.jogador_id.loc[Xte.index].values, np.random.default_rng(SEED))
    lin = [{"modelo": k, "acuracia": accuracy_score(yv, p), "ic95_inf": ic[k][0], "ic95_sup": ic[k][1],
            "f1_macro": f1_score(yv, p, average="macro")} for k, p in pred.items()]
    t = pd.DataFrame(lin).round(3); t.to_csv(TAB / "alvo_rating_modelos.csv", index=False, encoding="utf-8-sig")
    r = d.rating_sofascore
    corr = {p: g[["key_passes_p90", "assistencias_p90", "gols_p90"]].corrwith(r[g.index]).round(2).to_dict() for p, g in d.groupby("posicao")}
    R["rating"] = {"n": len(d), "tabela": t.to_dict("records"), "mediana": round(float(r.median()), 2),
                   "min": round(float(r.min()), 2), "max": round(float(r.max()), 2), "media": round(float(r.mean()), 2),
                   "correlacoes": corr, "melhores_parametros": {k: modelos[k].best_params_ for k in ("Random_Forest", "Gradient_Boosting")}}
    md.append("## Alvo = nota do Sofascore\n\n" + t.to_markdown(index=False) + f"\n\nNota: mediana {R['rating']['mediana']}, "
              f"faixa {R['rating']['min']}–{R['rating']['max']}\n\nCorrelações: {corr}\n")
    figura(acc_indice, t)


def figura(acc_indice, rating):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial", "font.size": 10, "text.color": "black", "axes.labelcolor": "black",
                         "xtick.color": "black", "ytick.color": "black"})
    nomes = ["Regressao_Logistica", "Random_Forest", "Gradient_Boosting"]
    rot = ["Regressão\nLogística", "Random\nForest", "Gradient\nBoosting"]
    a = pd.DataFrame(acc_indice).set_index("modelo").loc[nomes]; b = rating.set_index("modelo").loc[nomes]
    fig, ax = plt.subplots(figsize=(6.3, 3.4), dpi=300)
    x = np.arange(3); w = .36
    for dx, tb, cor, lab in ((-w / 2, a, "#4d4d4d", "Índice composto"), (w / 2, b, "#a6a6a6", "Nota do Sofascore")):
        barras = ax.bar(x + dx, tb.acuracia, w, color=cor, label=lab, yerr=[tb.acuracia - tb.ic95_inf, tb.ic95_sup - tb.acuracia],
                        capsize=3, error_kw={"elinewidth": 1, "ecolor": "black"})
        for bb, sup in zip(barras, tb.ic95_sup):
            ax.annotate(f"{bb.get_height():.2f}".replace(".", ","), (bb.get_x() + bb.get_width() / 2, sup),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.axhline(1 / 3, color="black", lw=1, ls="--"); ax.text(2.62, 1 / 3 + .015, "Acaso", fontsize=9, ha="right")
    ax.set_xticks(x); ax.set_xticklabels(rot); ax.set_ylim(0, 1); ax.set_ylabel("Acurácia no conjunto de teste")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    ax.legend(frameon=False, loc="upper left", fontsize=9, title="Variável-alvo", title_fontsize=9)
    ax.grid(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(1.5); ax.spines[s].set_color("black")
    fig.tight_layout(); fig.savefig(FIG / "figura_1_acuracia.png", facecolor="white"); plt.close(fig)


# ============================================================ main
def main():
    t0 = time.time()
    raw = pd.read_csv(BASE / "data/raw/dados_sofascore_normalizado.csv")
    base = base_revisada(raw)
    R["amostra"] = {"n": len(base), "brasil": int((base.regiao == "Brasil").sum()),
                    "classes": base.classe_desempenho.value_counts().to_dict(),
                    "posicoes": base.posicao.value_counts().reindex(POS).to_dict()}
    # quanto a nova regra do índice mudou as classes em relação à entrega
    ant_arq = BASE / "data/processed/dataset_modelagem.csv"      # base da versão defendida, se existir
    if ant_arq.exists():
        ant = pd.read_csv(ant_arq)
        assert (ant.jogador_id.values == base.jogador_id.values).all(), "bases fora de ordem"
        mud = base.classe_desempenho.values != ant.classe_desempenho.values
        R["mudanca_alvo"] = {"registros_mudaram": int(mud.sum()), "pct": round(float(mud.mean() * 100), 2),
                             "entre_xg_ausente": int((mud & base.xg_ausente.values).sum()),
                             "atacantes_mudaram": int((mud & (base.posicao == "ATA").values).sum())}
    md.append(f"Amostra: {R['amostra']}\n\nMudança de classe em relação à entrega: {R.get('mudanca_alvo')}\n")
    modelos, params, split = avaliacao_principal(base)
    agrupada(base, params)
    robustez(base, params, split)
    sensibilidade(raw, base, params)
    importancia(base, split)
    importancia_permutacao(base, modelos["Gradient_Boosting"].best_estimator_, split)
    regressao_indice(base, params, split)
    perfis(base); finalizacao(base); transferencia(base, params); por_liga(base)
    estabilidade(base)
    alvo_rating(base, R["modelos"]["tabela4"])
    (OUT / "resultados.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (OUT / "RESUMO_REVISAO_BANCA.md").write_text("\n".join(md), encoding="utf-8")
    log(f"Concluído em {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
