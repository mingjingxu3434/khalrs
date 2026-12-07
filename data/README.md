# KHALRS Data Preprocessing

This repository contains **only the data processing and dataset construction code** for the KHALRS study. It does not include model training, recommendation inference, or evaluation code.

The implementation follows the dataset construction procedure described in the manuscript:

1. remove duplicated user-item-timestamp interactions;
2. retain users and items with at least five interactions;
3. normalize metadata fields;
4. construct academic or education-oriented subsets;
5. generate knowledge graph triples;
6. split interactions chronologically for each user using a 70/10/20 train/validation/test ratio.

---

## 1. Project structure

```text
khalrs_data_processing/
├── config.py
├── preprocess.py
├── main.py
└── README.md
```

### `config.py`

Contains dataset-specific filtering vocabularies and global preprocessing settings.

### `preprocess.py`

Contains the main data processing functions:

- file loading;
- metadata normalization;
- domain filtering;
- user/item anonymization;
- 5-core filtering;
- chronological splitting;
- concept extraction;
- knowledge graph construction;
- processed file export.

### `main.py`

Command-line interface used to run the preprocessing pipeline.

---



## 2. Input files

At minimum, two files are required.

### Interaction file

The interaction table must contain:

```text
user_id
item_id
timestamp
```

The column names can be changed through command-line arguments.

Example:

```csv
user_id,item_id,timestamp
u001,b001,2025-01-01 09:20:00
u001,b003,2025-01-04 18:05:00
u002,b002,2025-01-08 14:10:00
```

### Metadata file

A typical metadata file may contain:

```text
item_id
title
category
keywords
resource_type
author
publisher
abstract
discipline
```

Not every field is mandatory. The pipeline uses fields that are actually available.

---



## 3. Processing procedure

### 3.1 Duplicate removal

Repeated records with identical:

```text
user
item
timestamp
```

are removed.

### 3.2 Metadata normalization

The implementation performs:

- Unicode NFKC normalization;
- lowercase conversion for English text;
- whitespace normalization;
- normalization of common resource type labels;
- splitting of multi-value category, keyword, author, and discipline fields.



## 4. Chronological split

Interactions are sorted by timestamp separately for each user.

The split is:

```text
Train       earliest 70%
Validation  next 10%
Test        latest 20%
```

This prevents later interactions from entering the training set for the same user.

---

