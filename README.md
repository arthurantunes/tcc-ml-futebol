# Classificação de desempenho de jogadores de futebol via machine learning

Código de análise do Trabalho de Conclusão de Curso do MBA em Gestão de Negócios Digitais e Inteligência Artificial da USP/Esalq. Os resultados são os da versão revisada, de dezembro de 2026.

- **Autor:** José Arthur Ortiz Antunes
- **Orientadora:** Nicole Cerci Mostagi

O trabalho avalia se algoritmos de aprendizado supervisionado conseguem classificar jogadores em três categorias de desempenho (baixo, médio e alto). As categorias vêm de um índice composto, ponderado por posição e construído a partir de estatísticas públicas do Sofascore. A amostra cobre o Campeonato Brasileiro Série A e as cinco principais ligas europeias, de 2021/2022 a 2023/2024, com 7.004 registros de jogador por temporada.

## Conteúdo

```
src/
  base_indice.py      métricas e pesos do índice por posição (Tabela 1), filtro de 450 minutos e conversão por 90 minutos
  analise_tcc.py      todas as análises do TCC (Tabelas 3 a 8, Figura 1 e testes complementares)
results_revisao_banca/
  tables/             tabelas geradas pelo script, em CSV
  figures/            Figura 1
  resultados.json     todos os números citados no texto
  RESUMO_REVISAO_BANCA.md
```

## O que o script faz

1. **Base e variável-alvo:**
   - mantém os registros com pelo menos 450 minutos e converte as contagens para valores por 90 minutos;
   - calcula o índice de cada posição como média ponderada de escores z, só com valores observados (eq. 1 e 2 do TCC);
   - nos registros sem expected goals, os pesos das demais métricas são reescalonados para somar um;
   - divide o índice em tercis dentro de cada posição.
2. **Modelos:**
   - Regressão Logística, Random Forest e XGBoost, com divisão estratificada 75/25 e semente 42;
   - busca em grade com validação cruzada de 5 partições, otimizando o F1-macro;
   - a imputação do expected goals (mediana da posição) fica dentro de um `Pipeline`, de modo que as medianas são estimadas só nos dados de treino, inclusive em cada partição da validação cruzada.
3. **Avaliação:**
   - acurácia, precisão, recall, F1-macro e kappa ponderado;
   - intervalos de confiança por 2.000 reamostragens *bootstrap* de atletas;
   - validação cruzada agrupada por jogador.
4. **Análises complementares:**
   - robustez ao tratamento dos ausentes e à construção do alvo só com o treino;
   - sensibilidade aos pesos do índice;
   - importância das variáveis (redução de impureza do Random Forest e permutação no Gradient Boosting);
   - comparação Brasil × Europa (teste t de Welch, d de Cohen e Mann-Whitney);
   - transferência do modelo entre os contextos;
   - estabilidade da classe entre temporadas;
   - nota do Sofascore como alvo alternativo;
   - regressão do índice contínuo.

## Como executar

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python src/analise_tcc.py        # leva cerca de 3 minutos
```

Com a variável de ambiente `QUICK=1`, o script roda uma versão reduzida para teste e grava em `results_revisao_banca_teste/`.

## Dados

Os dados não estão no repositório. Eles vêm do Sofascore e foram coletados em 8 e 9 de junho de 2026, pela interface pública que alimenta as páginas de estatísticas do site. Como pertencem ao Sofascore, não são redistribuídos aqui. A base tratada e o código de coleta podem ser solicitados ao autor, pelo e-mail indicado no TCC.

O script espera os arquivos abaixo:

- `data/raw/dados_sofascore_normalizado.csv`: uma linha por jogador, liga e temporada. As colunas usadas são:
  - identificação: `jogador_id`, `posicao` (GOL, ZAG, LAT, VOL, MEI ou ATA), `competicao`, `temporada`, `minutos_jogados`;
  - contagens da temporada: `gols`, `assistencias`, `finalizacoes`, `xg`, `xa`, `key_passes`, `dribles_certos`, `desarmes`, `interceptacoes`, `cortes`, `bloqueios`, `defesas` e `jogos_sem_sofrer`;
  - percentuais: `passes_certos_pct` e `duelos_aereos_pct`;
  - nota: `rating_sofascore`.

  A coluna `xa` contém as grandes chances criadas (`bigChancesCreated`), já que o Sofascore não informa assistências esperadas.
- `data/raw/sofascore/sofascore_<liga>_<temporada>.csv`: estatísticas originais por liga e temporada. São usadas só na Tabela 7, nas colunas `player_id`, `competicao`, `temporada`, `goalConversionPercentage` e `bigChancesMissed`.

## Licença

Código sob licença MIT. Os dados pertencem ao Sofascore.
