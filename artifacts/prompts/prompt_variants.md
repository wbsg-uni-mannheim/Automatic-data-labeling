# Alternative Labeling Prompts

The three alternative prompts of the prompt-wording test (Section 4.3). GPT-5.2 relabels 5,000 sampled training pairs of Abt-Buy, WDC Products, and DBLP-Scholar with each of them. `<record 1>` and `<record 2>` stand for the JSON records, which are serialized as in the standard prompt ([`entity_matching_labeling_prompt.txt`](entity_matching_labeling_prompt.txt)). The results are in [`../../results/prompt_variants.csv`](../../results/prompt_variants.csv).

The standard prompt is the *general-complex* prompt of Peeters et al. (Entity Matching using Large Language Models, EDBT 2025). The hand-written rules come from the same paper, without its instruction to answer with Yes or No.

**general-simple (all three benchmarks)**

System: `You are an expert entity matcher. Decide if two entity descriptions match. Return only valid JSON with exactly one field: {"match": true|false}.`

User: `Do the two entity descriptions match? Entity 1: '<record 1>'. Entity 2: '<record 2>'.`

**domain-complex, Abt-Buy and WDC Products**

System: `You are an expert entity matcher. Decide if two product descriptions refer to the same real-world product. Return only valid JSON with exactly one field: {"match": true|false}.`

User: `Do the two product descriptions refer to the same real-world product? Entity 1: '<record 1>'. Entity 2: '<record 2>'.`

**domain-complex, DBLP-Scholar**

System: `You are an expert entity matcher. Decide if two publication descriptions refer to the same real-world publication. Return only valid JSON with exactly one field: {"match": true|false}.`

User: `Do the two publication descriptions refer to the same real-world publication? Entity 1: '<record 1>'. Entity 2: '<record 2>'.`

**hand-written rules, Abt-Buy and WDC Products**

System: `You are an expert entity matcher. Decide if two product descriptions match. Return only valid JSON with exactly one field: {"match": true|false}.`

User:

```
The following rules regarding product features need to be observed:

1. The brand of matching products must be the same if available.
2. Model names of matching products must be the same if available.
3. Model numbers of matching products must be the same if available.
4. Additional features of matching products must be the same if available.
5. Matching attributes may not have the exact same surface form due to different case, typos, value formats.
6. If an attribute is missing for one description, it is likely still a match if the existing attributes match.

Do the following two product descriptions match? Entity 1: '<record 1>'. Entity 2: '<record 2>'.
```

**hand-written rules, DBLP-Scholar**

System: `You are an expert entity matcher. Decide if two publications match. Return only valid JSON with exactly one field: {"match": true|false}.`

User:

```
The following rules regarding publication features need to be observed:

1. The authors must be the same.
2. The title must be the same.
3. The venue should be the same but could differ.
4. The year should be the same but could differ.
5. Matching attributes may not have the exact same surface form due to different case, typos, value formats, etc.
6. If an attribute is missing for one publication, it is likely still a match if the existing attributes match.

Do the following two publications match? Entity 1: '<record 1>'. Entity 2: '<record 2>'.
```
