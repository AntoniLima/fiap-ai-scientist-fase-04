# Databricks notebook source
# MAGIC %md
# MAGIC # Gold: um documento por review, pronto para o RAG
# MAGIC
# MAGIC **Origem:** `workspace.silver.reviews` (carga mais recente)
# MAGIC **Destino:** `workspace.gold.reviews`
# MAGIC
# MAGIC A gold é a camada de consumo: uma linha por review, com o texto e os metadados
# MAGIC que o RAG usa para buscar e filtrar. Ela é uma foto atual (substituída a cada execução),
# MAGIC porque o índice vetorial não pode ter a mesma review duas vezes. O histórico fica
# MAGIC na bronze e na silver (particionadas por carga), no log de execuções e no histórico
# MAGIC de versões do Delta.

# COMMAND ----------

from pyspark.sql import functions as F

SILVER = "workspace.silver"
GOLD = "workspace.gold"

silver = spark.table(f"{SILVER}.reviews")
CARGA = silver.agg(F.max("_ingest_date")).first()[0]
silver = silver.filter(F.col("_ingest_date") == CARGA)

print(f"silver, carga {CARGA}:", silver.count(), "linhas")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Montagem do documento
# MAGIC
# MAGIC Seleção das colunas do contrato e uma coluna derivada, `sentimento`,
# MAGIC a partir da nota: negativa (1-2), neutra (3) e positiva (4-5).
# MAGIC Ela permite filtros como "o que os clientes insatisfeitos dizem sobre entrega".

# COMMAND ----------

gold = (
    silver
    .withColumn(
        "sentimento",
        F.when(F.col("nota") <= 2, "negativa")
         .when(F.col("nota") == 3, "neutra")
         .otherwise("positiva"),
    )
    .select(
        "review_id", "texto", "nota", "sentimento",
        "data",
        "data_compra",                        
        "categoria",
        "atrasou", "dias_atraso",
        "order_status",                       
        "uf", "order_id",
        F.col("_ingest_date").alias("carga_origem"),
    )
)

display(gold.groupBy("sentimento").count().orderBy("sentimento"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Conferência, gravação e log
# MAGIC
# MAGIC Checagens: `review_id` único, nenhum texto vazio e mesma quantidade de linhas da silver.
# MAGIC A tabela é gravada com Change Data Feed ativo, exigido pelo índice vetorial (Delta Sync),
# MAGIC e a execução é registrada em `workspace.controle.log_execucoes`.

# COMMAND ----------

total_gold = gold.count()
assert total_gold == silver.count(), "gold perdeu ou ganhou linhas"
assert total_gold == gold.select("review_id").distinct().count(), "review_id repetido"
assert gold.filter(F.col("texto").isNull() | (F.length("texto") == 0)).count() == 0, "texto vazio"
print("checagens: OK")

(gold.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .option("delta.enableChangeDataFeed", "true")
    .saveAsTable(f"{GOLD}.reviews"))

print("gravada:", spark.table(f"{GOLD}.reviews").count(), "linhas")

# COMMAND ----------

log = spark.createDataFrame(
    [("gold", "reviews", CARGA, silver.count(), total_gold, 0)],
    "camada string, tabela string, carga_origem date, "
    "linhas_entrada long, linhas_saida long, duplicados_removidos long",
).withColumn("executado_em", F.current_timestamp())

log.write.mode("append").saveAsTable("workspace.controle.log_execucoes")

display(spark.table("workspace.controle.log_execucoes").orderBy(F.desc("executado_em")))