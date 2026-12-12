# Revisão pós-banca: resultados com a configuração revisada

Amostra: {'n': 7004, 'brasil': 1324, 'classes': {'baixo': 2337, 'alto': 2335, 'medio': 2332}, 'posicoes': {'GOL': 491, 'ZAG': 1378, 'LAT': 1085, 'VOL': 1607, 'MEI': 687, 'ATA': 1756}}

Mudança de classe em relação à entrega: {'registros_mudaram': 254, 'pct': 3.63, 'entre_xg_ausente': 148, 'atacantes_mudaram': 254}

## Modelos (treino 5253, teste 1751, 25 atributos)

| modelo              |   acuracia |   ic95_inf |   ic95_sup |   precisao |   recall |   f1_macro |   kappa_ponderado |
|:--------------------|-----------:|-----------:|-----------:|-----------:|---------:|-----------:|------------------:|
| Regressao_Logistica |      0.621 |      0.598 |      0.644 |      0.618 |    0.621 |      0.62  |             0.623 |
| Random_Forest       |      0.806 |      0.786 |      0.824 |      0.808 |    0.806 |      0.807 |             0.84  |
| Gradient_Boosting   |      0.856 |      0.839 |      0.873 |      0.859 |    0.856 |      0.857 |             0.882 |

Diferença GB-RF 0.0503, IC (0.03401340939834151, 0.06701401127736961). Melhores parâmetros: {'Random_Forest': {'mod__max_depth': None, 'mod__min_samples_leaf': 1, 'mod__n_estimators': 400}, 'Gradient_Boosting': {'mod__learning_rate': 0.1, 'mod__max_depth': 5, 'mod__n_estimators': 400}}

Matriz de confusão GB:

|       |   baixo |   medio |   alto |
|:------|--------:|--------:|-------:|
| baixo |     518 |      63 |      3 |
| medio |      57 |     480 |     46 |
| alto  |       3 |      80 |    501 |

Erros 252; extremos 6; recall {'baixo': 0.887, 'medio': 0.823, 'alto': 0.858}

Por posição:

| posicao   |   n |   acuracia |
|:----------|----:|-----------:|
| GOL       | 121 |      0.603 |
| ZAG       | 333 |      0.868 |
| LAT       | 260 |      0.862 |
| VOL       | 428 |      0.853 |
| MEI       | 187 |      0.861 |
| ATA       | 422 |      0.917 |

## Validação agrupada (GroupKFold 5)

{'acuracias': [0.8551, 0.8651, 0.8658, 0.8565, 0.88], 'media': 0.8645, 'dp': 0.0099, 'f1_media': 0.8648}

## Robustez

| cenario                                                    |    n |   acuracia |   rotulos_teste_mudaram_pct |
|:-----------------------------------------------------------|-----:|-----------:|----------------------------:|
| Configuração revisada (sem bloqueios, imputação no treino) | 7004 |     0.8561 |                      nan    |
| Com bloqueios (imputação no treino)                        | 7004 |     0.8572 |                      nan    |
| Sem a variável expected goals                              | 7004 |     0.8287 |                      nan    |
| Medianas da base completa (procedimento anterior)          | 7004 |     0.8481 |                      nan    |
| Sem os registros com expected goals ausente                | 5065 |     0.8556 |                      nan    |
| Variável-alvo calculada só com o treino                    | 7004 |     0.8498 |                        1.66 |

Ausentes: {'xg': 1939, 'xg_europa_2122': 1879, 'bloqueios_disponiveis': 396, 'bloqueios_pct_ausente': 94.3, 'xg_ausente_atacantes': 458}

## Sensibilidade

| cenario                    |   mesma_classe_pct |   kappa |   spearman |
|:---------------------------|-------------------:|--------:|-----------:|
| Pesos iguais               |               91.2 |   0.934 |      0.982 |
| Pesos sorteados, média     |               89.6 |   0.922 |      0.98  |
| Pesos sorteados, 5% piores |               86.5 |   0.899 |      0.968 |

GB com pesos iguais: 0.8624

| posicao   | metrica_retirada   |   mesma_classe_pct |   kappa |
|:----------|:-------------------|-------------------:|--------:|
| GOL       | jogos_sem_sofrer   |               52.7 |   0.537 |
| GOL       | defesas            |               65.6 |   0.683 |
| GOL       | passes_certos_pct  |               71.5 |   0.777 |
| ZAG       | desarmes           |               67.3 |   0.73  |
| ZAG       | interceptacoes     |               73.4 |   0.791 |
| ZAG       | duelos_aereos_pct  |               73.1 |   0.777 |
| ZAG       | cortes             |               77.5 |   0.828 |
| LAT       | desarmes           |               71   |   0.768 |
| LAT       | assistencias       |               78.1 |   0.827 |
| LAT       | key_passes         |               75.7 |   0.805 |
| LAT       | interceptacoes     |               71.2 |   0.769 |
| VOL       | desarmes           |               64.5 |   0.681 |
| VOL       | interceptacoes     |               71.8 |   0.771 |
| VOL       | passes_certos_pct  |               71.7 |   0.771 |
| VOL       | key_passes         |               77.7 |   0.819 |
| MEI       | assistencias       |               77   |   0.821 |
| MEI       | key_passes         |               82.5 |   0.869 |
| MEI       | passes_certos_pct  |               78.3 |   0.834 |
| MEI       | gols               |               82.7 |   0.867 |
| ATA       | gols               |               73.7 |   0.782 |
| ATA       | xg                 |               89.3 |   0.92  |
| ATA       | finalizacoes       |               89.7 |   0.923 |
| ATA       | assistencias       |               87.1 |   0.902 |

## Importância (top 5)

- GOL: [('acerto de passes', 0.24), ('defesas', 0.207), ('cortes', 0.141), ('duelos aéreos', 0.085), ('desarmes', 0.069)]
- ZAG: [('interceptações', 0.215), ('desarmes', 0.185), ('duelos aéreos', 0.155), ('cortes', 0.122), ('acerto de passes', 0.066)]
- LAT: [('desarmes', 0.192), ('interceptações', 0.178), ('passes-chave', 0.14), ('assistências', 0.134), ('grandes chances criadas', 0.07)]
- VOL: [('desarmes', 0.23), ('interceptações', 0.18), ('acerto de passes', 0.166), ('passes-chave', 0.087), ('cortes', 0.05)]
- MEI: [('passes-chave', 0.189), ('assistências', 0.187), ('acerto de passes', 0.131), ('grandes chances criadas', 0.088), ('gols', 0.087)]
- ATA: [('gols', 0.378), ('expected goals', 0.178), ('finalizações', 0.153), ('assistências', 0.066), ('desarmes', 0.038)]

## Importância por permutação do Gradient Boosting (top 3, teste)

- GOL: [('defesas', 0.177), ('acerto de passes', 0.164), ('duelos aéreos', 0.07)]
- ZAG: [('desarmes', 0.287), ('interceptações', 0.261), ('duelos aéreos', 0.202)]
- LAT: [('desarmes', 0.238), ('interceptações', 0.227), ('passes-chave', 0.22)]
- VOL: [('desarmes', 0.327), ('interceptações', 0.262), ('acerto de passes', 0.218)]
- MEI: [('assistências', 0.213), ('passes-chave', 0.17), ('acerto de passes', 0.153)]
- ATA: [('gols', 0.412), ('expected goals', 0.147), ('finalizações', 0.114)]

## Regressão do índice + tercis

{'acuracia': 0.8966, 'kappa_ponderado': 0.918, 'extremos': 3, 'r2': 0.946}

## Perfis Brasil x Europa (valores observados)

| metrica          |   media_BR |   media_EU |      d |   p_welch |   n_BR |   n_EU |
|:-----------------|-----------:|-----------:|-------:|----------:|-------:|-------:|
| gols             |      0.111 |      0.126 | -0.094 |     0.001 |   1324 |   5680 |
| assistências     |      0.076 |      0.088 | -0.123 |     0     |   1324 |   5680 |
| finalizações     |      1.28  |      1.205 |  0.078 |     0.01  |   1324 |   5680 |
| expected goals   |      0.122 |      0.134 | -0.091 |     0.003 |   1292 |   3773 |
| passes-chave     |      0.95  |      0.874 |  0.109 |     0     |   1324 |   5680 |
| desarmes         |      1.552 |      1.528 |  0.027 |     0.378 |   1324 |   5680 |
| interceptações   |      0.825 |      0.823 |  0.003 |     0.916 |   1324 |   5680 |
| cortes           |      1.672 |      1.579 |  0.066 |     0.036 |   1324 |   5680 |
| acerto de passes |     80.495 |     79.088 |  0.184 |     0     |   1324 |   5680 |
| duelos aéreos    |     49.477 |     49.195 |  0.015 |     0.621 |   1324 |   5680 |
| dribles          |      0.885 |      0.812 |  0.093 |     0.003 |   1324 |   5680 |

Um registro por atleta:

| metrica          |   media_BR |   media_EU |      d |   p_welch |   n_BR |   n_EU |
|:-----------------|-----------:|-----------:|-------:|----------:|-------:|-------:|
| gols             |      0.109 |      0.12  | -0.074 |     0.058 |    773 |   2861 |
| assistências     |      0.072 |      0.081 | -0.104 |     0.008 |    773 |   2861 |
| finalizações     |      1.29  |      1.174 |  0.121 |     0.003 |    773 |   2861 |
| expected goals   |      0.121 |      0.133 | -0.083 |     0.047 |    757 |   1862 |
| passes-chave     |      0.943 |      0.84  |  0.149 |     0     |    773 |   2861 |
| desarmes         |      1.556 |      1.525 |  0.035 |     0.392 |    773 |   2861 |
| interceptações   |      0.83  |      0.81  |  0.035 |     0.379 |    773 |   2861 |
| cortes           |      1.691 |      1.587 |  0.073 |     0.082 |    773 |   2861 |
| acerto de passes |     80.066 |     78.466 |  0.207 |     0     |    773 |   2861 |
| duelos aéreos    |     48.66  |     48.671 | -0.001 |     0.989 |    773 |   2861 |
| dribles          |      0.878 |      0.811 |  0.086 |     0.037 |    773 |   2861 |

## Tabela 7

| indicador                            |   media_BR |   media_EU |   mediana_BR |   mediana_EU |       d |   p_welch |   p_mannwhitney |   n_BR |   n_EU |
|:-------------------------------------|-----------:|-----------:|-------------:|-------------:|--------:|----------:|----------------:|-------:|-------:|
| Conversão de finalizações (%)        |    10.1472 |    11.6213 |      10      |      11.11   | -0.2382 |    0.0017 |          0.0038 |    219 |    825 |
| Gols por 90 min                      |     0.2372 |     0.2668 |       0.2253 |       0.2405 | -0.1736 |    0.0182 |          0.0643 |    219 |    825 |
| Grandes chances perdidas por 90 min  |     0.2436 |     0.2689 |       0.2253 |       0.2287 | -0.1326 |    0.0701 |          0.2638 |    219 |    825 |
| Expected goals por 90 min            |     0.247  |     0.2775 |       0.2338 |       0.252  | -0.2237 |    0.0015 |          0.0362 |    219 |    825 |
| Expected goals por finalização       |     0.1069 |     0.1211 |       0.1088 |       0.1174 | -0.3388 |    0      |          0      |    219 |    825 |
| Gols menos expected goals por 90 min |    -0.0099 |    -0.0107 |      -0.0064 |      -0.0091 |  0.0077 |    0.9196 |          0.9705 |    219 |    825 |
| Finalizações por 90 min              |     2.2923 |     2.2373 |       2.2609 |       2.2281 |  0.0783 |    0.2721 |          0.2122 |    219 |    825 |

{'Europa': 825, 'Brasil': 219}

## Transferência

{'Europa->Brasil': 0.8603, 'Brasil->Europa': 0.7412, 'Europa->Europa (holdout)': 0.8585, 'Brasil->Brasil (holdout)': 0.7734, 'Europa (subamostras)->Brasil, média': 0.772, 'subamostras_min': 0.753, 'subamostras_max': 0.7938}

## Classes por liga (%)

| competicao     |   baixo |   medio |   alto |
|:---------------|--------:|--------:|-------:|
| Brasileirao    |    29.1 |    35.3 |   35.6 |
| Bundesliga     |    31.6 |    33.7 |   34.8 |
| La_Liga        |    38.2 |    33.6 |   28.2 |
| Ligue_1        |    27.9 |    33   |   39.1 |
| Premier_League |    33.3 |    30.5 |   36.2 |
| Serie_A_Italia |    39.7 |    33.5 |   26.9 |

qui2 86.4 p 2.78e-14; um registro: p 4.14e-07

## Estabilidade

{'pares': 3235, 'atletas': 2013, 'concordancia': np.float64(50.9), 'acaso': np.float64(33.4), 'kappa': 0.455, 'p': np.float64(4.270869823217491e-148)}

Um par: {'pares': 2013, 'atletas': 2013, 'concordancia': np.float64(50.5), 'acaso': np.float64(33.4), 'kappa': 0.439, 'p': np.float64(3.761625513720487e-86)}

| classe_desempenho   |   baixo |   medio |   alto |
|:--------------------|--------:|--------:|-------:|
| baixo               |    57.5 |    30.9 |   11.5 |
| medio               |    31.7 |    38.5 |   29.8 |
| alto                |    11.4 |    31.6 |   56.9 |

Por posição: {'ATA': 50.6, 'GOL': 48.6, 'LAT': 50.1, 'MEI': 56.3, 'VOL': 53.7, 'ZAG': 46.4}

## Alvo = nota do Sofascore

| modelo              |   acuracia |   ic95_inf |   ic95_sup |   f1_macro |
|:--------------------|-----------:|-----------:|-----------:|-----------:|
| Regressao_Logistica |      0.571 |      0.547 |      0.594 |      0.561 |
| Random_Forest       |      0.588 |      0.565 |      0.611 |      0.578 |
| Gradient_Boosting   |      0.579 |      0.555 |      0.602 |      0.57  |

Nota: mediana 6.84, faixa 5.97–8.05

Correlações: {'ATA': {'key_passes_p90': 0.48, 'assistencias_p90': 0.43, 'gols_p90': 0.52}, 'GOL': {'key_passes_p90': 0.16, 'assistencias_p90': -0.01, 'gols_p90': nan}, 'LAT': {'key_passes_p90': 0.52, 'assistencias_p90': 0.4, 'gols_p90': 0.26}, 'MEI': {'key_passes_p90': 0.68, 'assistencias_p90': 0.53, 'gols_p90': 0.53}, 'VOL': {'key_passes_p90': 0.49, 'assistencias_p90': 0.4, 'gols_p90': 0.33}, 'ZAG': {'key_passes_p90': 0.2, 'assistencias_p90': 0.18, 'gols_p90': 0.32}}
