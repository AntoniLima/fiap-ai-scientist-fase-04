# Databricks notebook source
# MAGIC %md
# MAGIC # Silver: reviews limpas, sem dados pessoais e cruzadas com pedido e categoria
# MAGIC
# MAGIC **Origem:** `workspace.bronze` (a carga mais recente de cada tabela)
# MAGIC **Destino:** `workspace.silver.reviews`
# MAGIC
# MAGIC Etapas:
# MAGIC 1. Ler a carga mais recente da bronze
# MAGIC 2. Montar o texto (título + comentário) e descartar reviews sem texto
# MAGIC 3. Mascarar dados pessoais (e-mail, CPF, telefone)
# MAGIC 4. Cruzar com pedidos: status, atraso e UF
# MAGIC 5. Cruzar com a categoria do produto
# MAGIC 6. Uma linha por `review_id`, conferência e gravação

# COMMAND ----------

#configuração e leitura da bronze
from pyspark.sql import functions as F
from pyspark.sql import Window

BRONZE = "workspace.bronze"
SILVER = "workspace.silver"

def ler_bronze(nome):
    """Lê só a carga mais recente de uma tabela da bronze."""
    df = spark.table(f"{BRONZE}.{nome}")
    ultima = df.agg(F.max("_ingest_date")).first()[0]
    return df.filter(F.col("_ingest_date") == ultima)

reviews_bronze = ler_bronze("reviews")
print("reviews na carga mais recente:", reviews_bronze.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Texto da review
# MAGIC
# MAGIC Junta título e comentário num campo só (`texto`) e descarta reviews sem texto,
# MAGIC que não servem de evidência para o RAG.
# MAGIC Acentos e a palavra "não" são mantidos: mudam o sentido da frase.

# COMMAND ----------

reviews = (
    reviews_bronze
    .withColumn(
        "texto",
        F.concat_ws(". ", F.trim("review_comment_title"), F.trim("review_comment_message")),
    )
    .withColumn("texto", F.trim(F.regexp_replace("texto", r"\s+", " ")))
    .filter(F.length("texto") > 3)
)

print("reviews com texto:", reviews.count())
display(reviews.select("review_id", "review_score", "texto").limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Dados pessoais
# MAGIC
# MAGIC E-mails, CPFs e telefones citados nos comentários são trocados por marcadores
# MAGIC (`[EMAIL]`, `[CPF]`, `[TELEFONE]`). A base é pública, mas o RAG não deve
# MAGIC devolver dados pessoais nas respostas (cuidado com LGPD, aula de ética).

# COMMAND ----------

PII = [
    ("[EMAIL]", r"[\w.+-]+@[\w-]+\.[\w.]+"),
    ("[CPF]", r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"),
    ("[TELEFONE]", r"\(?\b\d{2}\)?\s?9?\d{4}[-\s]?\d{4}\b"),
]

reviews = reviews.withColumn("texto_original", F.col("texto"))
for marcador, padrao in PII:
    reviews = reviews.withColumn("texto", F.regexp_replace("texto", padrao, marcador))

mascaradas = reviews.filter(F.col("texto") != F.col("texto_original"))
print("reviews com algum dado mascarado:", mascaradas.count())
display(mascaradas.select("texto_original", "texto").limit(10))

reviews = reviews.drop("texto_original")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Pedidos: status, atraso e UF
# MAGIC
# MAGIC Da tabela de pedidos vêm o status, se a entrega atrasou (data real × data estimada)
# MAGIC e quantos dias. Da tabela de clientes vem a UF.
# MAGIC Pedido não entregue fica com `atrasou` nulo, e não falso: não dá para saber se atrasaria.

# COMMAND ----------

pedidos = (
    ler_bronze("orders")
    .withColumn("entregue_em", F.to_timestamp("order_delivered_customer_date"))
    .withColumn("estimado_em", F.to_timestamp("order_estimated_delivery_date"))
    .withColumn("data_compra", F.to_date("order_purchase_timestamp"))          # novo
    .withColumn("atrasou", F.to_date("entregue_em") > F.to_date("estimado_em"))  # só a data, sem a hora
    .withColumn("dias_atraso", F.datediff("entregue_em", "estimado_em"))
    .join(
        ler_bronze("customers").select("customer_id", F.col("customer_state").alias("uf")),
        "customer_id",
        "left",
    )
    .select("order_id", "order_status", "data_compra", "atrasou", "dias_atraso", "uf")  # + data_compra
)

print("pedidos:", pedidos.count())
display(pedidos.groupBy("atrasou").count().orderBy("atrasou"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Categoria do produto
# MAGIC
# MAGIC Um pedido pode ter vários itens. Usamos a categoria do primeiro item
# MAGIC (`order_item_id = 1`), que representa o pedido. O nome da categoria fica
# MAGIC em português, a mesma língua das reviews.

# COMMAND ----------

categorias = (
    ler_bronze("items")
    .filter(F.col("order_item_id").cast("int") == 1)
    .join(ler_bronze("products"), "product_id", "left")
    .select("order_id", F.col("product_category_name").alias("categoria"))
    .dropDuplicates(["order_id"])
)

print("pedidos com categoria:", categorias.count())
print("categorias distintas:", categorias.select("categoria").distinct().count())
display(categorias.groupBy("categoria").count().orderBy(F.desc("count")).limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Junção, tipos e duplicados
# MAGIC
# MAGIC As reviews são cruzadas com pedidos e categorias, e os tipos são corrigidos
# MAGIC (nota como número, data como data).
# MAGIC Um mesmo `review_id` pode aparecer ligado a mais de um pedido. Fica só a primeira
# MAGIC ocorrência, porque o `review_id` é a citação do RAG e precisa ser único.
# MAGIC A silver é recriada por completo a cada execução, a partir da carga mais recente da bronze;
# MAGIC a coluna `_ingest_date` registra de qual carga cada linha veio.

# COMMAND ----------

juntas = (
    reviews
    .join(pedidos, "order_id", "left")
    .join(categorias, "order_id", "left")
    .withColumn("nota", F.col("review_score").cast("int"))
    .withColumn("data", F.to_date("review_creation_date"))
)

janela = Window.partitionBy("review_id").orderBy("data", "order_id")

silver = (
    juntas
    .withColumn("_ordem", F.row_number().over(janela))
    .filter(F.col("_ordem") == 1)
    .select(
        "review_id", "order_id", "texto", "nota", "data","data_compra",
        "categoria", "order_status", "atrasou", "dias_atraso", "uf",
        "_ingest_date",
    )
)

total_texto = reviews.count()
total_silver = silver.count()
print("reviews com texto:   ", total_texto)
print("linhas na silver:    ", total_silver)
print("duplicados removidos:", total_texto - total_silver)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Conferência e gravação
# MAGIC
# MAGIC Checagens antes de gravar: `review_id` único e quantidade de nulos por coluna.
# MAGIC A tabela é gravada em `workspace.silver.reviews`.

# COMMAND ----------

distintos = silver.select("review_id").distinct().count()
assert total_silver == distintos, "review_id repetido na silver"
print("review_id único: OK")

nulos = silver.select(
    *[F.sum(F.col(c).isNull().cast("int")).alias(c)
      for c in ["nota", "data", "categoria", "atrasou", "uf"]]
)
display(nulos)

# COMMAND ----------

CARGA = silver.agg(F.max("_ingest_date")).first()[0]
tabela = f"{SILVER}.reviews"
writer = silver.write.format("delta").mode("overwrite").option("mergeSchema", "true")

if spark.catalog.tableExists(tabela):
    writer.option("replaceWhere", f"_ingest_date = '{CARGA}'").saveAsTable(tabela)
else:
    writer.partitionBy("_ingest_date").saveAsTable(tabela)

print(f"gravada: {total_silver} linhas (carga {CARGA})")

# COMMAND ----------

spark.sql("CREATE SCHEMA IF NOT EXISTS workspace.controle")

log = spark.createDataFrame(
    [("silver", "reviews", CARGA, reviews_bronze.count(), total_silver, total_texto - total_silver)],
    "camada string, tabela string, carga_origem date, "
    "linhas_entrada long, linhas_saida long, duplicados_removidos long",
).withColumn("executado_em", F.current_timestamp())

log.write.mode("append").saveAsTable("workspace.controle.log_execucoes")

display(spark.table("workspace.controle.log_execucoes").orderBy(F.desc("executado_em")))