# Dicionário de dados dos documentos

Documentos usados pelo RAG: as avaliações da Olist já limpas, na tabela `workspace.gold.reviews`.

## 1. Visão geral

| Item | Valor |
|---|---|
| Tabela | `workspace.gold.reviews` (Delta, Unity Catalog) |
| Granularidade | 1 linha = 1 review = 1 documento |
| Chave | `review_id` (única, validada por assert no notebook) |
| Total | 41.495 documentos (carga de 12/12/2026) |
| Último reprocessamento | 20/12/2026: inclusão de `data_compra` e `order_status` e nova regra de `atrasou` |
| Chunking | Não há. As reviews são curtas, então cada uma vira um único documento |
| Atualização | Retrato da última carga da silver, regravado a cada execução do `03_gold` |
| Change Data Feed | Ativo, exigido pelo índice Delta Sync do Vector Search |

O histórico de cargas fica na bronze e na silver (partição por `_ingest_date`) e no log de execuções. A gold guarda só a carga atual, para o índice vetorial não ter reviews duplicadas.

## 2. Colunas

| Coluna | Tipo | Descrição | Origem | Regra | Nulos |
|---|---|---|---|---|---|
| `review_id` | string | Identificador da review | `reviews.review_id` | Duplicados removidos (fica 1 linha por id) | 0 |
| `texto` | string | Título + comentário da review | `reviews.review_comment_title` e `review_comment_message` | Junta título e comentário com `". "`, normaliza espaços, descarta textos com até 3 caracteres e mascara PII. Acentos e o "não" são mantidos | 0 |
| `nota` | int | Nota dada pelo cliente | `reviews.review_score` | Convertida para inteiro, de 1 a 5 | 0 |
| `sentimento` | string | Sentimento derivado da nota | `nota` | `negativa` (1–2), `neutra` (3), `positiva` (4–5) | 0 |
| `data` | date | Data da **avaliação** (quando o cliente escreveu) | `reviews.review_creation_date` | Convertida para data | 0 |
| `data_compra` | date | Data da **compra** | `orders.order_purchase_timestamp` | Convertida para data, sem a hora | 0 |
| `categoria` | string | Categoria do produto, em português | `products.product_category_name` | Categoria do primeiro item do pedido (`order_item_id = 1`) | 1.110 |
| `atrasou` | boolean | Se a entrega passou do prazo estimado | `orders` | Compara **só as datas**: `to_date(order_delivered_customer_date) > to_date(order_estimated_delivery_date)`. Entrega no próprio dia do prazo não é atraso | 1.859 |
| `dias_atraso` | int | Diferença em dias entre a entrega e o prazo | `orders` | Entrega − prazo estimado. Positivo = atrasou; negativo = chegou antes | Mesmos casos de `atrasou` |
| `order_status` | string | Situação do pedido | `orders.order_status` | Valores originais da Olist, em inglês (ver seção 3) | 0 |
| `uf` | string | Estado do cliente | `customers.customer_state` | Pedido → cliente → estado | 0 |
| `order_id` | string | Pedido avaliado | `reviews.order_id` | — | 0 |
| `carga_origem` | date | Carga da silver que gerou o documento | `silver._ingest_date` | Data da ingestão | 0 |

**Por que há nulos:**
- `categoria`: o pedido não tem item cadastrado ou o produto não tem categoria.
- `atrasou` e `dias_atraso`: o pedido não tem data de entrega, por exemplo porque foi cancelado ou ainda não tinha sido entregue.

## 3. Valores possíveis

**`nota` e `sentimento`**

| Sentimento | Notas | Documentos |
|---|---|---|
| negativa | 1 e 2 | 10.813 |
| neutra | 3 | 3.501 |
| positiva | 4 e 5 | 27.181 |

**Marcadores de PII em `texto`**

| Marcador | Substitui |
|---|---|
| `[EMAIL]` | Endereços de e-mail |
| `[CPF]` | CPF, com ou sem pontuação |
| `[TELEFONE]` | Telefones com DDD, fixo ou celular |

Na carga de 12/12/2026, 3 textos tiveram PII mascarada, e os 3 foram conferidos manualmente.

**`order_status`**

| Valor | Significado |
|---|---|
| `delivered` | Entregue ao cliente |
| `shipped` | Enviado, em trânsito |
| `canceled` | Cancelado |
| `unavailable` | Indisponível |
| `invoiced` | Faturado, ainda não enviado |
| `processing` | Em processamento |
| `created` | Criado |
| `approved` | Pagamento aprovado |

Cerca de 1.860 documentos (4,5%) vêm de pedidos que não chegaram a `delivered`. Eles explicam praticamente todos os 1.859 nulos de `atrasou` e `dias_atraso`: sem data de entrega, não dá para saber se houve atraso.

**Duas datas, dois usos:** `data_compra` responde "o que reclamaram das compras de tal período"; `data` responde "o que os clientes disseram em tal período". Em 43% dos documentos, o mês das duas é diferente (a avaliação sai, em mediana, 12 dias depois da compra).

**`categoria`**: 74 categorias distintas. A mais frequente é `cama_mesa_banho`.

## 4. Uso no RAG

| Papel | Colunas |
|---|---|
| Texto que vira embedding | `texto` |
| Citação obrigatória na resposta | `review_id` |
| Filtros de metadados | `nota`, `sentimento`, `categoria`, `data`, `data_compra`, `atrasou`, `dias_atraso`, `order_status`, `uf` |
| Exibição na interface | `texto`, `nota`, `categoria`, `data` |
| Rastreabilidade | `order_id`, `carga_origem` |

Exemplos de filtro: "reclamações de entrega atrasada" → `atrasou = true` e `sentimento = 'negativa'`; "o que dizem em SP sobre móveis" → `uf = 'SP'` e `categoria` de móveis.

## 5. Linhagem

```
CSV (Kaggle)         99.224 reviews
  └─ bronze          99.224   cópia fiel do CSV, particionada por _ingest_date
      └─ silver      41.806   só reviews com texto (mais de 3 caracteres)
                     41.495   311 duplicados de review_id removidos
          └─ gold    41.495   + sentimento, sem perda de linhas
```

| Etapa | Notebook | O que muda |
|---|---|---|
| Ingestão | `ingest/ingest.py` | Baixa os 9 CSVs e envia ao volume `/Volumes/workspace/bronze/raw` |
| Bronze | `databricks/01_bronze.py` | 8 tabelas Delta, sem alteração, com `_ingested_at`, `_source_file` e `_ingest_date` |
| Silver | `databricks/02_silver.py` | Monta o texto, mascara PII, junta pedido, entrega, categoria e UF, remove duplicados |
| Gold | `databricks/03_gold.py` | Adiciona `sentimento`, seleciona as colunas do contrato e ativa o Change Data Feed |

## 6. Tabela de controle

`workspace.controle.log_execucoes`, gravada em append por bronze, silver e gold. Cada execução acrescenta linhas e nunca apaga as anteriores.

| Coluna | Tipo | Descrição |
|---|---|---|
| `camada` | string | `bronze`, `silver` ou `gold` |
| `tabela` | string | Tabela processada |
| `carga_origem` | date | Carga (`_ingest_date`) processada |
| `linhas_entrada` | long | Linhas lidas |
| `linhas_saida` | long | Linhas gravadas |
| `duplicados_removidos` | long | Duplicados descartados na etapa |
| `executado_em` | timestamp | Momento da execução (UTC) |

Consulta para auditar uma carga:

```sql
SELECT * FROM workspace.controle.log_execucoes
WHERE carga_origem = '2026-12-12'
ORDER BY executado_em;
```