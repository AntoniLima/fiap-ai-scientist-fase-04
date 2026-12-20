# Voice of Customer Intelligence com RAG — Olist

> Assistente que responde perguntas em linguagem natural sobre as avaliações de clientes da Olist, sempre mostrando quais avaliações sustentam cada resposta, e que recusa quando não há evidência suficiente.

**Tech Challenge — Fase 4 · FIAP POSTECH AI Scientist · Grupo 12**
**Vídeo:** _em breve_ · **Entrega:** 19/01/2027

| Etapa | Status |
|---|---|
| Ingestão e arquitetura medalhão (bronze, silver, gold) | ✅ Concluída |
| Embeddings e indexação | 🚧 Em andamento |
| Pipeline RAG, evidências e recusas | 🚧 Em andamento |
| Avaliação | 🚧 Em andamento |
| Interface e vídeo | 🚧 Em andamento |

---

## Sumário

1. [Problema de negócio](#1-problema-de-negócio)
2. [Resultado em uma tabela](#2-resultado-em-uma-tabela)
3. [Arquitetura](#3-arquitetura)
4. [Base de dados e preparação](#4-base-de-dados-e-preparação)
5. [Embeddings e indexação](#5-embeddings-e-indexação)
6. [Pipeline RAG](#6-pipeline-rag)
7. [Evidências e rastreabilidade](#7-evidências-e-rastreabilidade)
8. [Perguntas sem evidência suficiente](#8-perguntas-sem-evidência-suficiente)
9. [Metadados e exploração contextual](#9-metadados-e-exploração-contextual-desafio-adicional)
10. [Avaliação](#10-avaliação)
11. [Exemplos de perguntas e respostas](#11-exemplos-de-perguntas-e-respostas)
12. [Desafios, decisões e trade-offs](#12-desafios-decisões-e-trade-offs)
13. [Tecnologias e bibliotecas](#13-tecnologias-e-bibliotecas)
14. [Instalação e execução](#14-instalação-e-execução)
15. [Limitações, riscos e ética](#15-limitações-riscos-e-ética)
16. [Equipe](#16-equipe)

---

## 1. Problema de negócio

Uma empresa de e-commerce acumula milhares de avaliações de clientes e não tem uma forma rápida de identificar os principais problemas, elogios e padrões. Ler tudo é inviável, e resumos genéricos não mostram de onde veio cada conclusão.

A solução transforma as avaliações numa base de conhecimento consultável. O gestor pergunta, por exemplo:

- Quais são os principais problemas relatados pelos clientes?
- O que os clientes relatam sobre problemas de entrega?
- Quais aspectos da compra são mais elogiados?
- Quais avaliações sustentam que há atrasos recorrentes na entrega?

E recebe uma resposta fundamentada, com as avaliações que a sustentam.

## 2. Resultado em uma tabela

> Em construção: preenchida com os resultados da [seção 10](#10-avaliação).

| Grupo de perguntas | Métrica | Resultado | Comando |
|---|---|---|---|
| Pontuais | recall@k, faithfulness | — | — |
| Agregadas | cobertura de temas | — | — |
| Recusas | acerto nos três casos | — | — |
| Todas | latência e custo por consulta | — | — |

## 3. Arquitetura

### 3.1 Construção da base de conhecimento

```mermaid
flowchart LR
    A[(Kaggle<br/>base Olist)] -->|ingest.py| B["Volume raw<br/>9 CSVs"]
    B --> C["Bronze<br/>8 tabelas Delta<br/>partição por data de carga"]
    C --> D["Silver<br/>reviews com texto, PII mascarada,<br/>pedido, atraso, UF e categoria"]
    D --> E["Gold<br/>um documento por review<br/>+ sentimento"]
    E --> F[Embeddings]
    F --> G[(Banco vetorial)]
    C -. registro .-> L[(Log de execuções)]
    D -. registro .-> L
    E -. registro .-> L
```

### 3.2 Fluxo de uma consulta

> Proposta. Os ramos tracejados dependem das decisões da [seção 5](#5-embeddings-e-indexação).

```mermaid
flowchart TD
    A[Pergunta do usuário] --> B["Transformação da pergunta<br/>reescrita + filtros de metadados"]
    B -- fora do escopo --> R1[Recusa: fora do escopo]
    B --> C[Busca vetorial com filtros]
    B -. a decidir .-> C2[Busca BM25]
    C --> D[Fusão e re-ranking]
    C2 -.-> D
    D -- nada acima do limiar --> R2[Recusa: nenhuma avaliação relevante]
    D --> E[Seleção e construção do contexto]
    E -- evidência insuficiente --> R3[Recusa: evidência insuficiente]
    E --> F[Geração com o LLM]
    F --> G[Resposta com as avaliações citadas]
```

### 3.3 Onde a solução roda

| Etapa | Onde | Observação |
|---|---|---|
| Ingestão (`ingest/ingest.py`) | Máquina local | Baixa do Kaggle e envia ao Databricks |
| Bronze, silver e gold | Databricks Free Edition | Gratuito; notebooks em `databricks/` |
| Embeddings, índice e RAG | A definir | Ver [seção 5](#5-embeddings-e-indexação) |

A extração roda localmente porque a Free Edition restringe o acesso à internet de saída a poucos domínios.

## 4. Base de dados e preparação

**Base:** [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), cerca de 100 mil pedidos de 2016 a 2018.

### 4.1 Perfil dos dados

| Indicador | Valor |
|---|---:|
| Avaliações na base | 99.224 |
| Avaliações com texto (título ou comentário) | 41.806 (42%) |
| `review_id` repetidos entre pedidos | 311 |
| Avaliações com dados pessoais no texto | 3 |
| Pedidos entregues com atraso | 6.535 (6,8% dos entregues) |
| Avaliações com texto negativas (nota 1 ou 2) | 26% |

Quem escreve tende a estar muito satisfeito ou muito insatisfeito: a proporção de notas baixas entre as avaliações com texto é bem maior que na base inteira.

### 4.2 Seleção dos dados

A bronze carrega 8 dos 9 CSVs. A tabela `geolocation` (61 MB) fica de fora, porque o projeto não usa coordenadas.

| Tabela bronze | Linhas |
|---|---:|
| `reviews` | 99.224 |
| `orders` | 99.441 |
| `items` | 112.650 |
| `products` | 32.951 |
| `customers` | 99.441 |
| `sellers` | 3.095 |
| `payments` | 103.886 |
| `category_translation` | 71 |

### 4.3 Limpeza e preparação dos textos

- **Leitura correta dos CSVs.** Os comentários têm quebras de linha e aspas dentro do texto. Lido do jeito padrão, o arquivo de avaliações gera 104.162 linhas, com avaliações partidas; com `multiLine` e `escape`, gera as 99.224 corretas.
- **Texto único.** Título e comentário viram um campo `texto`, com espaços e quebras de linha normalizados. Textos com até 3 caracteres são descartados.
- **Acentos e a palavra "não" são mantidos**, porque mudam o sentido da frase.
- **Dados pessoais mascarados** antes de qualquer embedding ou envio ao LLM: e-mails, CPFs e telefones viram `[EMAIL]`, `[CPF]` e `[TELEFONE]`. Três avaliações continham telefones ou CPF.
- **Duplicados.** Um mesmo `review_id` aparece ligado a mais de um pedido em 311 casos. Fica a primeira ocorrência, porque o `review_id` é a citação do RAG e precisa ser único.

### 4.4 Tratamento de valores ausentes

| Campo | Ausentes | Tratamento |
|---|---:|---|
| Texto da avaliação | 57.418 | Avaliação descartada: sem texto não há evidência |
| `atrasou` | 1.859 | Mantido nulo: pedido não entregue, não dá para saber se atrasaria |
| `categoria` | 1.110 | Mantido nulo: pedido sem item ou produto sem categoria |
| `nota`, `data`, `data_compra`, `order_status`, `uf` | 0 | — |

### 4.5 Organização dos documentos

Cada avaliação é um documento. Como os textos são curtos, não há fatiamento (chunking); a decisão que importa é **quais metadados acompanham o texto**, porque são eles que permitem filtrar a busca.

| Coluna | Uso |
|---|---|
| `review_id` | Citação da evidência |
| `texto` | Conteúdo para embedding e busca |
| `nota`, `sentimento` | Filtros: negativa (1-2), neutra (3), positiva (4-5) |
| `data` | Filtro por período da avaliação |
| `data_compra` | Filtro por período da compra |
| `categoria` | Filtro por tipo de produto |
| `atrasou`, `dias_atraso` | Filtro por problemas de entrega (entrega no dia do prazo não conta como atraso) |
| `order_status` | Filtro por situação do pedido (entregue, cancelado, em trânsito...) |
| `uf` | Filtro por estado do cliente |
| `order_id`, `carga_origem` | Rastreabilidade |

Resultado: `workspace.gold.reviews`, com **41.495 documentos**.
Descrição completa de cada coluna, origem, regras e linhagem: [docs/DICIONARIO.md](docs/DICIONARIO.md).

### 4.6 Histórico e rastreabilidade

- **Bronze e silver particionadas por data de carga** (`_ingest_date`). Cada execução substitui só a partição do dia, e as cargas anteriores são preservadas para auditoria e reprocessamento.
- **Gold como foto atual**, substituída a cada execução, porque o índice vetorial não pode ter a mesma avaliação duas vezes. O histórico fica nas camadas de baixo.
- **Log de execuções** em `workspace.controle.log_execucoes`: camada, carga de origem, linhas de entrada e saída e duplicados removidos.
- **Histórico de versões do Delta**, consultável com `DESCRIBE HISTORY`.
- **Change Data Feed** ativo na gold, exigido pelo Vector Search do Databricks.

## 5. Embeddings e indexação

> Em construção.

## 6. Pipeline RAG

> Em construção.

### 6.1 Transformação da pergunta
### 6.2 Recuperação semântica
### 6.3 Seleção dos conteúdos mais relevantes
### 6.4 Construção do contexto
### 6.5 Geração da resposta
### 6.6 Perguntas agregadas

## 7. Evidências e rastreabilidade

> Em construção.

## 8. Perguntas sem evidência suficiente

> Em construção.

### 8.1 Pergunta fora do escopo
### 8.2 Nenhuma avaliação relevante
### 8.3 Evidência insuficiente

## 9. Metadados e exploração contextual (desafio adicional)

> Em construção. Os metadados da gold já permitem filtrar por nota, sentimento, período, categoria, atraso e UF (ver [4.5](#45-organização-dos-documentos)).

## 10. Avaliação

> Em construção.

### 10.1 Conjunto de teste
### 10.2 Métricas por grupo
### 10.3 Resultados
### 10.4 Onde o sistema falha

## 11. Exemplos de perguntas e respostas

> Em construção.

### 11.1 Perguntas do enunciado
### 11.2 Perguntas com metadados
### 11.3 Recusas

## 12. Desafios, decisões e trade-offs

| Decisão | Motivo | Alternativa descartada |
|---|---|---|
| Uma avaliação = um documento | Textos curtos; o `review_id` vira a citação | Chunking por tamanho fixo |
| Descartar avaliações sem texto | Sem texto não há evidência para recuperar | Usar só a nota |
| Manter acentos e "não" | Mudam o sentido da frase | Remover stop words padrão |
| Bronze e silver particionadas por carga | Auditar e reprocessar cargas passadas | Sobrescrever a tabela inteira |
| Gold como foto atual | O índice não pode duplicar avaliações | Gold particionada |
| `geolocation` fora da bronze | Não é usada pelo projeto | Carregar os 9 CSVs |

## 13. Tecnologias e bibliotecas

| Tecnologia | Uso |
|---|---|
| Python 3.12 | Ingestão e pipeline |
| `kagglehub` | Download da base |
| `databricks-sdk` | Envio dos CSVs ao Databricks |
| Databricks Free Edition (PySpark, Delta Lake, Unity Catalog) | Arquitetura medalhão |

> Lista completa com o restante do pipeline em construção.

## 14. Instalação e execução

### 14.1 Pré-requisitos e credenciais

- Python 3.12 e Git.
- Conta gratuita no [Databricks Free Edition](https://www.databricks.com/try).
- Arquivo `.env` na raiz, a partir do `.env.example`:

```env
DATABRICKS_HOST=https://<seu-workspace>.cloud.databricks.com
DATABRICKS_TOKEN=<token pessoal>
# só se o download do Kaggle pedir login
KAGGLE_USERNAME=
KAGGLE_KEY=
```

### 14.2 Execução

**1. Ambiente e ingestão (local)**

```bash
python -m venv .venv
source .venv/Scripts/activate      # Git Bash; no PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python ingest/ingest.py --upload   # baixa do Kaggle e envia a /Volumes/workspace/bronze/raw
```

**2. Medalhão (Databricks)**

Importar os notebooks de `databricks/` e rodar em ordem:

| Notebook | Entrada | Saída |
|---|---|---|
| `01_bronze` | CSVs do volume `raw` | 8 tabelas em `workspace.bronze` |
| `02_silver` | `workspace.bronze` | `workspace.silver.reviews` |
| `03_gold` | `workspace.silver.reviews` | `workspace.gold.reviews` |

> As próximas etapas (índice, RAG, avaliação e interface) serão incluídas aqui.

### 14.3 Estrutura do repositório

```text
├── ingest/        # extração do Kaggle e envio ao Databricks
├── databricks/    # notebooks da bronze, silver e gold
├── src/           # pipeline RAG
├── eval/          # conjunto de teste e métricas
├── app/           # interface
├── notebooks/     # análises exploratórias
├── docs/          # dicionário de dados e documentação complementar
├── tests/         # testes
└── data/          # dados locais (fora do git)
```

## 15. Limitações, riscos e ética

- **Viés da base:** pedidos de 2016 a 2018 e apenas clientes que escreveram comentário (42% das avaliações).
- **Privacidade (LGPD):** o texto livre pode conter dados pessoais. E-mails, CPFs e telefones são mascarados antes de gerar embeddings ou enviar texto ao LLM.
- **Metadados incompletos:** `atrasou` e `categoria` têm valores ausentes (ver [4.4](#44-tratamento-de-valores-ausentes)).
- **Texto informal:** gírias, erros de digitação e textos em maiúsculas afetam a recuperação.
- **Prompt injection pelo próprio dado:** o texto da avaliação entra no contexto do LLM. _Proteção em construção._
- **Alucinação residual e custo do LLM:** _em construção._

## 16. Equipe

| Nome | GitHub | 
|---|---|
| Amanda Leite | [@amandacleite](https://github.com/amandacleite) |
| Antonio Lima | [@AntoniLima](https://github.com/AntoniLima) |
| Joviniano Lira | [@LiraJoviniano](https://github.com/LiraJoviniano) |
| Luiza Cunha | [@luizafcunha](https://github.com/luizafcunha) |
| Vinicius Moutinho | [@ViniciusMoutinhoDev](https://github.com/ViniciusMoutinhoDev) |
