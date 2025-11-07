import pandas as pd
import random
from mlxtend.frequent_patterns import apriori, association_rules

# ------------------------------
# STEP 1: Generate Synthetic Dataset (10,000 Transactions)
# ------------------------------
items = ['Milk', 'Bread', 'Butter', 'Jam', 'Cheese', 'Eggs', 'Coffee', 'Tea',
         'Sugar', 'Cereal', 'Yogurt', 'Banana', 'Apple', 'Juice', 'Chocolate']

transactions = []
for _ in range(10000):
    n_items = random.randint(2, 8)
    transaction = random.sample(items, n_items)
    transactions.append(transaction)

all_items = sorted(list(set(i for t in transactions for i in t)))
encoded_data = []
for t in transactions:
    encoded_data.append([1 if item in t else 0 for item in all_items])

df = pd.DataFrame(encoded_data, columns=all_items)

print("✅ Dataset generated successfully with 10,000 transactions!")
print(df.head())

# ------------------------------
# STEP 2: Apply Apriori Algorithm
# ------------------------------
frequent_itemsets = apriori(df, min_support=0.02, use_colnames=True)
print(f"\n✅ Frequent itemsets found: {len(frequent_itemsets)}")
print(frequent_itemsets.head(10))

# ------------------------------
# STEP 3: Generate Association Rules
# ------------------------------
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)
print(f"\n✅ Association rules generated: {len(rules)}")

# ------------------------------
# STEP 4: Display First 1000 Rules
# ------------------------------
pd.set_option('display.max_rows', 1000)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

print("\n📊 Showing first 1000 association rules:")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(1000))
