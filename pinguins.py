import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import OLSInfluence
from scipy import stats

AZUL, VERMELHO = "#1A237E", "#C62828"
CORES = {"Adelie": "#1A237E", "Chinstrap": "#C62828", "Gentoo": "#E08A00"}
sns.set_theme(style="whitegrid", font_scale=1.0)
os.makedirs("figuras_py", exist_ok=True)

def mostrar(nome):
    plt.tight_layout()
    plt.savefig(f"figuras_py/{nome}.png", dpi=200)
    plt.show()

# LEITURA E LIMPEZA --------------------------------------------------------------
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

def titulo(texto):
    print(f"\n---------- {texto} ----------")

brutos = pd.read_csv("06_Pinguins_comprimento_nadadeira.csv")

titulo("1.2 PRIMEIRAS 5 LINHAS DA BASE BRUTA")
print(brutos.head())

titulo("1.3 TAMANHO DA BASE BRUTA")
n_linhas, n_colunas = brutos.shape
print(f"Linhas (pinguins):   {n_linhas}")
print(f"Colunas (variáveis): {n_colunas}")

titulo("1.4 TIPO DE CADA VARIÁVEL")
print(brutos.dtypes)

titulo("1.5 VALORES VAZIOS NA POR COLUNA")
print(brutos.isna().sum())

titulo("1.6 LINHAS DUPLICADAS")
print(f"Linhas duplicadas: {brutos.duplicated().sum()}")

df = brutos.dropna().copy()
df["year"] = df["year"].astype(str)

titulo("1.7 BASE APÓS A LIMPEZA")
print(f"Linhas antes:     {len(brutos)}")
print(f"Linhas removidas: {len(brutos) - len(df)}")
print(f"Linhas depois:    {len(df)}")
# --------------------------------------------------------------------------------

# MEDIDAS -------------------------------------------------------------------------
VARS_NUM = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
def medidas(x):
    return pd.Series({"Média": x.mean(), "Mediana": x.median(), "DP": x.std(),
                      "CV_pct": 100 * x.std() / x.mean(), "Mín": x.min(), "Máx": x.max()})

titulo("2.1 MEDIDAS DESCRITIVAS (TODOS JUNTOS)")
print(df[VARS_NUM].apply(medidas).round(2))

titulo("2.2 MÉDIA E DESVIO-PADRÃO POR ESPÉCIE")
print(df.groupby("species")[VARS_NUM].agg(["mean", "std"]).round(2))

titulo("2.3 CONTAGEM: ESPÉCIE × ILHA")
print(pd.crosstab(df["species"], df["island"]))

titulo("2.4 CONTAGEM: ESPÉCIE × SEXO")
print(pd.crosstab(df["species"], df["sex"]))

titulo("2.5 CONTAGEM POR ANO")
print(df["year"].value_counts().sort_index())
# --------------------------------------------------------------------------------

# GRÁFICOS EXPLORATÓRIOS ----------------------------------------------------------
titulo("3.1 DISPERSÃO: NADADEIRA × MASSA CORPORAL (TODOS JUNTOS)")
plt.figure(figsize=(7, 5))
plt.scatter(df["body_mass_g"], df["flipper_length_mm"], color=AZUL, alpha=0.6)
plt.title("Nadadeira × massa corporal — todos juntos")
plt.xlabel("body_mass_g (g)"); plt.ylabel("flipper_length_mm (mm)")
mostrar("01_dispersao_geral")

titulo("3.2 DISPERSÃO: NADADEIRA × MASSA CORPORAL (POR ESPÉCIE)")
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="body_mass_g", y="flipper_length_mm",
                hue="species", palette=CORES, alpha=0.7)
plt.title("Nadadeira × massa corporal — por espécie")
mostrar("02_dispersao_especie")

titulo("3.3 HISTOGRAMAS (TODOS JUNTOS)")
fig, eixos = plt.subplots(2, 2, figsize=(10, 7))
for ax, v in zip(eixos.ravel(), VARS_NUM):
    ax.hist(df[v], bins=20, color=AZUL, edgecolor="white"); ax.set_title(v)
fig.suptitle("Histogramas — todos juntos")
mostrar("03_hist_geral")

titulo("3.4 HISTOGRAMAS (POR ESPÉCIE)")
fig, eixos = plt.subplots(2, 2, figsize=(10, 7))
for ax, v in zip(eixos.ravel(), VARS_NUM):
    sns.histplot(data=df, x=v, hue="species", palette=CORES, bins=20,
                 alpha=0.6, ax=ax, legend=(v == VARS_NUM[0]))
    ax.set_title(v)
fig.suptitle("Histogramas — por espécie")
mostrar("04_hist_especie")

titulo("3.5 BOXPLOTS (TODOS JUNTOS)")
fig, eixos = plt.subplots(2, 2, figsize=(10, 7))
for ax, v in zip(eixos.ravel(), VARS_NUM):
    ax.boxplot(df[v], patch_artist=True, boxprops=dict(facecolor=AZUL, alpha=0.6))
    ax.set_title(v)
fig.suptitle("Boxplots — todos juntos")
mostrar("05_box_geral")

titulo("3.6 BOXPLOTS (POR ESPÉCIE)")
fig, eixos = plt.subplots(2, 2, figsize=(10, 7))
for ax, v in zip(eixos.ravel(), VARS_NUM):
    sns.boxplot(data=df, x="species", y=v, hue="species", palette=CORES, ax=ax)
    ax.set_title(v); ax.set_xlabel("")
fig.suptitle("Boxplots — por espécie")
mostrar("06_box_especie")

titulo("3.7 NADADEIRA POR SEXO, ILHA E ANO (COR = ESPÉCIE)")
fig, eixos = plt.subplots(1, 3, figsize=(15, 5))
for ax, cat in zip(eixos, ["sex", "island", "year"]):
    sns.boxplot(data=df, x=cat, y="flipper_length_mm", hue="species",
                palette=CORES, ax=ax)
    ax.set_title(f"Nadadeira por {cat} e espécie")
mostrar("07_box_categoricas")

titulo("3.8 MATRIZ DE DISPERSÃO (TODOS JUNTOS)")
g = sns.pairplot(df, vars=VARS_NUM, plot_kws=dict(color=AZUL, alpha=0.5),
                 diag_kws=dict(color=AZUL))
g.figure.suptitle("Matriz de dispersão — todos juntos", y=1.02)
mostrar("08_pairs_geral")
# --------------------------------------------------------------------------------

# CORRELAÇÕES E EFEITO DE AGRUPAMENTO ---------------------------------------------
cor = df[VARS_NUM].corr()

titulo("4.1 MATRIZ DE CORRELAÇÕES")
print(cor.round(3))

titulo("4.2 MAPA DE CALOR DAS CORRELAÇÕES")
plt.figure(figsize=(6, 5))
sns.heatmap(cor, annot=True, fmt=".2f", cmap=sns.diverging_palette(10, 250, as_cmap=True),
            vmin=-1, vmax=1, center=0)
plt.title("Matriz de correlações")
mostrar("09_heatmap_cor")

titulo("4.3 MATRIZ DE DISPERSÃO (POR ESPÉCIE)")
g = sns.pairplot(df, vars=VARS_NUM, hue="species", palette=CORES,
                 plot_kws=dict(alpha=0.6))
g.figure.suptitle("Matriz de dispersão — por espécie", y=1.02)
mostrar("10_pairs_especie")

titulo("4.4 BILL_DEPTH × BILL_LENGTH (TODOS JUNTOS)")
plt.figure(figsize=(7, 5))
sns.regplot(data=df, x="bill_length_mm", y="bill_depth_mm", ci=None,
            scatter_kws=dict(color=AZUL, alpha=0.6), line_kws=dict(color=VERMELHO))
plt.title(f"bill_depth × bill_length — todos juntos "
          f"(r = {df['bill_length_mm'].corr(df['bill_depth_mm']):.3f})")
mostrar("11_simpson_geral")

titulo("4.5 CORRELAÇÃO BILL_DEPTH × BILL_LENGTH POR ESPÉCIE")
print(df.groupby("species").apply(
    lambda d: round(d["bill_length_mm"].corr(d["bill_depth_mm"]), 3),
    include_groups=False))

titulo("4.6 BILL_DEPTH × BILL_LENGTH (POR ESPÉCIE; TRACEJADA = TODOS)")
plt.figure(figsize=(7, 5))
for esp, d in df.groupby("species"):
    sns.regplot(data=d, x="bill_length_mm", y="bill_depth_mm", ci=None,
                color=CORES[esp], label=esp, scatter_kws=dict(alpha=0.6))
sns.regplot(data=df, x="bill_length_mm", y="bill_depth_mm", ci=None, scatter=False,
            color="black", line_kws=dict(linestyle="--"))
plt.legend(); plt.title("bill_depth × bill_length — por espécie (tracejada: todos)")
mostrar("12_simpson_especie")
# --------------------------------------------------------------------------------

# MODELO INICIAL ------------------------------------------------------------------
TERMOS = ["bill_length_mm", "bill_depth_mm", "body_mass_g",
          "C(species)", "C(island)", "C(sex)", "C(year)"]

def ajustar(termos, dados=df):
    f = "flipper_length_mm ~ " + (" + ".join(termos) if termos else "1")
    return smf.ols(f, data=dados).fit()

modelo_completo = ajustar(TERMOS)

titulo("5.1 RESUMO DO MODELO COMPLETO (TODAS AS VARIÁVEIS)")
print(modelo_completo.summary())
# --------------------------------------------------------------------------------

# MULTICOLINEARIDADE (VIF > 10 = SEVERA) ------------------------------------------
def vif(modelo):
    X = pd.DataFrame(modelo.model.exog, columns=modelo.model.exog_names).iloc[:, 1:]
    R = np.corrcoef(X.values, rowvar=False).reshape(X.shape[1], X.shape[1])
    return pd.Series(np.diag(np.linalg.inv(R)), index=X.columns).round(2)

titulo("6.1 VIF DO MODELO COMPLETO")
print(vif(modelo_completo))

# >>> EDITE conforme o VIF acima. Palpite: island (quase determinada pela espécie).
VAR_REMOVIDA = "C(island)"
termos_sem = [t for t in TERMOS if t != VAR_REMOVIDA]
modelo_sem = ajustar(termos_sem)

titulo("6.2 VARIÁVEL REMOVIDA")
print(VAR_REMOVIDA)

titulo("6.3 VIF DO MODELO SEM A VARIÁVEL REMOVIDA")
print(vif(modelo_sem))
# --------------------------------------------------------------------------------

# SELEÇÃO POR AIC (STEPWISE NOS DOIS SENTIDOS, COMO O stepAIC DO R) ---------------
def step_aic(termos_iniciais, termos_todos, criterio="aic"):
    atual = list(termos_iniciais)
    valor = lambda ts: getattr(ajustar(ts), criterio)
    melhor = valor(atual)
    print(f"Início: {atual}  {criterio.upper()}={melhor:.2f}")
    while True:
        cands = [([x for x in atual if x != t], f"- {t}") for t in atual]
        cands += [(atual + [t], f"+ {t}") for t in termos_todos if t not in atual]
        if not cands:
            break
        v, nova, acao = min(((valor(c), c, d) for c, d in cands), key=lambda z: z[0])
        if v < melhor - 1e-9:
            atual, melhor = nova, v
            print(f"{acao}  ->  {criterio.upper()}={v:.2f}")
        else:
            break
    return atual

titulo("7.1 PASSO A PASSO DO STEPWISE (AIC)")
termos_final = step_aic(termos_sem, termos_sem, "aic")
modelo_final = ajustar(termos_final)

titulo("7.2 RESUMO DO MODELO FINAL")
print(modelo_final.summary())

titulo("7.3 INTERVALOS DE CONFIANÇA (95%) DOS COEFICIENTES")
print(modelo_final.conf_int().round(3))

titulo("7.4 STEPWISE POR BIC (PARA COMPARAÇÃO)")
termos_bic = step_aic(termos_sem, termos_sem, "bic")
print("Termos escolhidos pelo BIC:", termos_bic)

titulo("7.5 COMPARAÇÃO DOS MODELOS")
candidatos = {"Completo": modelo_completo, "Sem_variavel": modelo_sem,
              "Final_AIC": modelo_final}
print(pd.DataFrame({
    "R2": {k: m.rsquared for k, m in candidatos.items()},
    "R2_aj": {k: m.rsquared_adj for k, m in candidatos.items()},
    "VIF_max": {k: vif(m).max() for k, m in candidatos.items()},
    "AIC": {k: m.aic for k, m in candidatos.items()},
    "BIC": {k: m.bic for k, m in candidatos.items()},
}).round(4))
# --------------------------------------------------------------------------------

# DIAGNÓSTICO DO MODELO FINAL -----------------------------------------------------
infl = OLSInfluence(modelo_final)
res_stud = infl.resid_studentized_external        # equivalente ao rstudent() do R
ajustados = modelo_final.fittedvalues

titulo("8.1 GRÁFICOS DE RESÍDUOS")
fig, eixos = plt.subplots(2, 2, figsize=(11, 8))
ax = eixos[0, 0]                                  # resíduos vs ajustados
ax.scatter(ajustados, res_stud, color=AZUL, alpha=0.7)
ax.axhline(0, color="black"); ax.axhline(2, ls="--", color=VERMELHO); ax.axhline(-2, ls="--", color=VERMELHO)
ax.set(title="Resíduos vs ajustados", xlabel="Valores ajustados", ylabel="Resíduo studentizado")
ax = eixos[0, 1]                                  # resíduos vs índice
ax.scatter(range(len(res_stud)), res_stud, color=AZUL, alpha=0.7)
ax.axhline(0, color="black"); ax.axhline(2, ls="--", color=VERMELHO); ax.axhline(-2, ls="--", color=VERMELHO)
ax.set(title="Resíduos vs índice", xlabel="Índice", ylabel="Resíduo studentizado")
ax = eixos[1, 0]                                  # histograma
ax.hist(res_stud, bins=20, density=True, color=AZUL, edgecolor="white")
xs = np.linspace(res_stud.min(), res_stud.max(), 200)
ax.plot(xs, stats.norm.pdf(xs), color=VERMELHO)
ax.set(title="Histograma dos resíduos (curva: N(0,1))", xlabel="Resíduo studentizado")
ax = eixos[1, 1]                                  # Q-Q
stats.probplot(res_stud, dist="norm", plot=ax)
ax.set_title("Normal Q-Q")
mostrar("13_diagnostico")

titulo("8.2 TESTE DE NORMALIDADE (SHAPIRO-WILK)")
print(stats.shapiro(modelo_final.resid))

def envelope(modelo, nsim=99, semente=2024):
    rng = np.random.default_rng(semente)
    X = modelo.model.exog
    n, p = X.shape
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    h = np.diag(H)
    sims = np.empty((n, nsim))
    for i in range(nsim):
        y = rng.standard_normal(n)
        e = y - H @ y
        s2 = e @ e / (n - p)
        s2_i = ((n - p) * s2 - e**2 / (1 - h)) / (n - p - 1)
        sims[:, i] = np.sort(e / np.sqrt(s2_i * (1 - h)))
    r = res_stud.values
    ordem = np.argsort(r)
    out = pd.DataFrame({
        "obs": modelo.model.data.row_labels[ordem],
        "teorico": stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25)),
        "residuo": r[ordem],
        "inferior": sims.min(axis=1), "mediana": np.median(sims, axis=1),
        "superior": sims.max(axis=1)})
    out["fora"] = (out["residuo"] < out["inferior"]) | (out["residuo"] > out["superior"])
    return out

env = envelope(modelo_final)

titulo("8.3 ENVELOPE SIMULADO (99 SIMULAÇÕES)")
plt.figure(figsize=(7, 5))
plt.fill_between(env["teorico"], env["inferior"], env["superior"], color="lightgrey")
plt.plot(env["teorico"], env["mediana"], "--", color="black")
cor_pts = np.where(env["fora"], VERMELHO, AZUL)
plt.scatter(env["teorico"], env["residuo"], c=cor_pts, s=18)
for _, l in env[env["fora"]].iterrows():
    plt.annotate(str(l["obs"]), (l["teorico"], l["residuo"]), fontsize=8)
plt.title("Normal de probabilidades com envelope simulado")
plt.xlabel("Quantis da N(0,1)"); plt.ylabel("Resíduo studentizado")
mostrar("14_envelope")

titulo("8.4 PONTOS FORA DO ENVELOPE")
print(f"Quantidade: {env['fora'].sum()}")
print(f"Observações (índice original): {list(env.loc[env['fora'], 'obs'])}")
# --------------------------------------------------------------------------------

# PONTOS ATÍPICOS, DE ALAVANCA E INFLUENTES ---------------------------------------
n_obs, p_par = int(modelo_final.nobs), len(modelo_final.params)
tab = pd.DataFrame({
    "obs": df.index, "species": df["species"].values,
    "residuo": res_stud.values,
    "alavancagem": infl.hat_matrix_diag,
    "cook": infl.cooks_distance[0]})
tab["atipico"] = tab["residuo"].abs() > 2             # |resíduo| > 2
tab["alavanca"] = tab["alavancagem"] > 2 * p_par / n_obs   # h_ii > 2p/n
tab["influente"] = tab["cook"] > 4 / n_obs                 # Cook > 4/n

titulo("9.1 LIMIARES USADOS")
print(f"Alavancagem (2p/n): {2 * p_par / n_obs:.4f}")
print(f"Distância de Cook (4/n): {4 / n_obs:.4f}")

titulo("9.2 QUANTIDADE DE OBSERVAÇÕES POR CRITÉRIO")
print(tab[["atipico", "alavanca", "influente"]].sum())

titulo("9.3 OBSERVAÇÕES ATÍPICAS, DE ALAVANCA E/OU INFLUENTES")
print(tab[tab[["atipico", "alavanca", "influente"]].any(axis=1)]
      .sort_values("cook", ascending=False).round(4).to_string(index=False))

titulo("9.4 GRÁFICO DA DISTÂNCIA DE COOK")
plt.figure(figsize=(10, 4))
plt.bar(range(n_obs), tab["cook"], color=np.where(tab["influente"], VERMELHO, AZUL))
plt.axhline(4 / n_obs, ls="--", color=VERMELHO)
plt.title("Distância de Cook"); plt.xlabel("Índice"); plt.ylabel("Cook")
mostrar("15_cook")
# --------------------------------------------------------------------------------

# REMOÇÃO DOS INFLUENTES ----------------------------------------------------------
df_sem = df.drop(index=tab.loc[tab["influente"], "obs"])
modelo_refinado = ajustar(termos_final, df_sem)

titulo("10.1 COEFICIENTES: MODELO FINAL × MODELO SEM OS INFLUENTES")
coefs = pd.DataFrame({"Modelo_final": modelo_final.params,
                      "Modelo_refinado": modelo_refinado.params})
coefs["Dif_pct"] = 100 * (coefs["Modelo_refinado"] - coefs["Modelo_final"]) / coefs["Modelo_final"]
print(coefs.round(4))

titulo("10.2 COMPARAÇÃO GERAL DOS MODELOS")
print(pd.DataFrame({
    "n": [int(m.nobs) for m in (modelo_completo, modelo_final, modelo_refinado)],
    "R2": [m.rsquared for m in (modelo_completo, modelo_final, modelo_refinado)],
    "R2_aj": [m.rsquared_adj for m in (modelo_completo, modelo_final, modelo_refinado)],
    "Sigma": [np.sqrt(m.scale) for m in (modelo_completo, modelo_final, modelo_refinado)],
}, index=["Completo", "Final", "Final refinado"]).round(4))
# --------------------------------------------------------------------------------

# PREVISÕES PARA DOIS CONJUNTOS DE VALORES ----------------------------------------
# Valores de exemplo: ajuste como quiser. Todas as colunas devem existir.
novos = pd.DataFrame({
    "species": ["Adelie", "Gentoo"], "island": ["Torgersen", "Biscoe"],
    "bill_length_mm": [39, 47], "bill_depth_mm": [18, 15],
    "body_mass_g": [3700, 5000], "sex": ["male", "female"], "year": ["2008", "2008"]})
pred = modelo_final.get_prediction(novos).summary_frame(alpha=0.05)

titulo("11.1 VALORES DAS VARIÁVEIS USADOS (x1 E x2)")
print(novos)

titulo("11.2 INTERVALO DE CONFIANÇA 95% PARA O VALOR MÉDIO")
print(pred[["mean", "mean_ci_lower", "mean_ci_upper"]].round(2))

titulo("11.3 INTERVALO DE PREDIÇÃO 95% PARA UMA NOVA OBSERVAÇÃO")
print(pred[["mean", "obs_ci_lower", "obs_ci_upper"]].round(2))

titulo("11.4 GRÁFICO: IC DA MÉDIA × INTERVALO DE PREDIÇÃO")
plt.figure(figsize=(6, 5))
x = np.arange(len(novos))
plt.errorbar(x - 0.08, pred["mean"], yerr=[pred["mean"] - pred["mean_ci_lower"],
             pred["mean_ci_upper"] - pred["mean"]], fmt="o", color=AZUL, capsize=5,
             label="Confiança (média)")
plt.errorbar(x + 0.08, pred["mean"], yerr=[pred["mean"] - pred["obs_ci_lower"],
             pred["obs_ci_upper"] - pred["mean"]], fmt="o", color=VERMELHO, capsize=5,
             label="Predição (nova obs.)")
plt.xticks(x, ["x1", "x2"]); plt.ylabel("flipper_length_mm (mm)")
plt.title("IC da média × intervalo de predição (95%)"); plt.legend()
mostrar("16_intervalos")
# --------------------------------------------------------------------------------

# VALIDAÇÃO TREINO/TESTE (OPCIONAL) -----------------------------------------------
treino = df.sample(frac=0.7, random_state=123)
teste = df.drop(treino.index)
m_tr = ajustar(termos_final, treino)
prev = m_tr.predict(teste)
real = teste["flipper_length_mm"]

def metricas(real, prev):
    return pd.Series({"RMSE": np.sqrt(((real - prev) ** 2).mean()),
                      "MAE": (real - prev).abs().mean(),
                      "MAPE": 100 * ((real - prev).abs() / real).mean(),
                      "R2": np.corrcoef(real, prev)[0, 1] ** 2})

titulo("12.1 TAMANHO DOS CONJUNTOS")
print(f"Treino: {len(treino)} linhas")
print(f"Teste:  {len(teste)} linhas")

titulo("12.2 MÉTRICAS NO TREINO E NO TESTE")
print(pd.DataFrame({"Treino": metricas(treino["flipper_length_mm"], m_tr.fittedvalues),
                    "Teste": metricas(real, prev)}).T.round(4))

titulo("12.3 COBERTURA DO INTERVALO DE PREDIÇÃO DE 95% NO TESTE")
ip = m_tr.get_prediction(teste).summary_frame(alpha=0.05)
cobertura = ((real >= ip["obs_ci_lower"]) & (real <= ip["obs_ci_upper"])).mean()
print(f"Cobertura: {cobertura:.3f}  (o esperado é perto de 0.95)")
# --------------------------------------------------------------------------------