# Databricks notebook source
# MAGIC %md
# MAGIC %md
# MAGIC # Bronze: CSVs da Olist viram tabelas Delta
# MAGIC
# MAGIC **Origem:** `/Volumes/workspace/bronze/raw` (CSVs enviados pelo `ingest.py`)
# MAGIC **Destino:** schema `workspace.bronze`, uma tabela por CSV
# MAGIC
# MAGIC A bronze é uma cópia fiel da fonte: nenhum dado é alterado.
# MAGIC Só acrescentamos duas colunas de controle: quando foi carregado e de qual arquivo veio.

# COMMAND ----------

from datetime import date

INGEST_DATE = date.today().isoformat()   # ex.: "2026-12-12"
print("data da carga:", INGEST_DATE)

VOLUME = "/Volumes/workspace/bronze/raw" 
SCHEMA = "workspace.bronze"

# nome da tabela -> arquivo CSV (geolocation fica de fora: o projeto não usa)
TABELAS = {
    "reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

print(f"{len(TABELAS)} tabelas configuradas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Leitura dos CSVs
# MAGIC
# MAGIC Os comentários dos clientes têm quebras de linha e aspas no meio do texto.
# MAGIC Lido do jeito padrão, o Spark parte essas reviews em várias linhas.
# MAGIC
# MAGIC | Leitura | Linhas em `reviews` |
# MAGIC |---|---|
# MAGIC | Padrão | 104.162 (errado: reviews partidas) |
# MAGIC | Com `multiLine` e `escape` | 99.224 (correto) |
# MAGIC
# MAGIC Por isso todos os CSVs são lidos com essas duas opções.

# COMMAND ----------

from pyspark.sql import functions as F

def ler_csv(arquivo):
    return (
        spark.read
        .option("header", True)
        .option("multiLine", True)
        .option("escape", '"')
        .csv(f"{VOLUME}/{arquivo}")
        .withColumn("_ingested_at", F.current_timestamp())
        .withColumn("_source_file", F.lit(arquivo))
        .withColumn("_ingest_date", F.lit(INGEST_DATE).cast("date"))
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gravação das tabelas
# MAGIC
# MAGIC Cada tabela é particionada por `_ingest_date`. Cada execução grava só a partição do dia:
# MAGIC rodar de novo no mesmo dia substitui aquele dia, e as cargas de dias anteriores são preservadas.
# MAGIC Isso permite auditar o que a fonte trazia em cada data e reprocessar uma carga passada.

# COMMAND ----------

for nome, arquivo in TABELAS.items():
    df = ler_csv(arquivo)
    tabela = f"{SCHEMA}.{nome}"
    writer = df.write.format("delta").mode("overwrite")

    if spark.catalog.tableExists(tabela):
        # substitui só a partição de hoje; as datas anteriores ficam
        writer.option("replaceWhere", f"_ingest_date = '{INGEST_DATE}'").saveAsTable(tabela)
    else:
        writer.partitionBy("_ingest_date").saveAsTable(tabela)

    print(f"{nome:22} gravada (partição {INGEST_DATE})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Conferência
# MAGIC
# MAGIC Linhas por tabela e por data de carga. Os totais da carga devem bater com os CSVs de origem.

# COMMAND ----------

for nome in TABELAS:
    contagem = (
        spark.table(f"{SCHEMA}.{nome}")
        .groupBy("_ingest_date").count()
        .collect()
    )
    for linha in contagem:
        print(f"{nome:22} {linha['_ingest_date']}  {linha['count']:>8,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ##Gravando log
# MAGIC Gravando os log's na bronze para manter a rastreabilidade.

# COMMAND ----------

LOG = "workspace.controle.log_execucoes"

linhas = []
for nome, arquivo in TABELAS.items():
    entrada = ler_csv(arquivo).count()
    saida = (spark.table(f"{SCHEMA}.{nome}")
             .filter(F.col("_ingest_date") == INGEST_DATE)
             .count())
    if entrada != saida:
        print(f"Atenção: {nome} leu {entrada} e gravou {saida}")
    linhas.append(("bronze", nome, date.fromisoformat(INGEST_DATE), entrada, saida, 0))

schema_log = ("camada string, tabela string, carga_origem date, "
              "linhas_entrada long, linhas_saida long, duplicados_removidos long")

log_df = (spark.createDataFrame(linhas, schema_log)
          .withColumn("executado_em", F.current_timestamp()))

log_df.write.format("delta").mode("append").saveAsTable(LOG)
display(log_df)