
## Overview ##


Welcome to the ESADE DSF2026 Final Project Challenge.

Your task is to build a model that predicts a credit decision on individual customers. We have been provided with historical data that was manually resolved by analysts, and the goal is to automate this process.

Each row represents one loan application. For past applications, the bank's historical credit decision is known. For new applications, the decision has been obscured. Your task is to train a machine learning model that approximates the bank's historical credit-decision process and predicts whether each new loan application would be approved. The final goal is to substitute human workers for this new system, or to rather reduce their workload (they will only verify a random subsample every month).

This is a binary classification problem. Use the available data features to evaluate wheter the bank should grant or not a new loan to each customer. Training samples belong to about 4 years of data, and test samples all belong to May 2026 applications. The outcome of your model will be used to grant or deny these new loan applications.

You are expected to maximize predictive performance, but also consider whether the variables used would be acceptable in a real credit-decisioning context, including potential legal and regulatory limitations.

Submissions are evaluated on the test set using the competition metric, and the leaderboard will rank models by performance.

Goal: Get the best predictive performance while keeping your solution clean, reproducible, and well-validated.

Good luck!

Start
8 days ago
Close
6 days to go
Description
link
keyboard_arrow_up
Predict the binary target:

credit_decision
where:

1 = approved
0 = rejected
Evaluation
link
keyboard_arrow_up
Submissions are evaluated on accuracy score between the predicted label and the observed target.

Submission File

For each row in test.csv, submit a predicted decision of approval or denial.

Your submission file must follow the format of sample_submission.csv:

id,credit_decision
12345678,0
23456789,1
34567890,0
...
The value in credit_decision should be either 0 or 1.

Private and Public Leaderboards

The test dataset has been further split into two subsets:

One of them will be used to evaluate your score in the Public Leaderboard.
The second one will remain private until the competition deadline. This structure allows you to have guidance on the quality of your approach, but prevents p-hacking or reverse engineering the private dataset.
Bear in mind that, due to that split, your final score can differ slightly from your "public leaderboard".

Only the private leaderboard score will be considered towards grading the final project. Remember that also your presentation / report will be taken into account for your final grading.


## Competition rules (read before submitting): ## 

Play fair. Use only the provided dataset (and permitted public resources). No data leakage, no label inference, no sharing solutions/code across teams, and no using the test set to tune your model.

Team size. Work in teams of 1–3 people. Exceptionally, teams of 4 people will be accepted (please write privately to the professor for his approval). Important: Teams must be registered before the first submission, and members cannot switch teams mid-competition.

Do your own work. You’re encouraged to discuss ideas at a high level, but each team must implement and write up its own solution. If you use external libraries or references, cite them in your notebook/report.

Submit responsibly. Keep submissions reasonable (avoid “spam submissions” just to probe the leaderboard). Focus on sound validation and reproducibility.

Learn and enjoy. The goal is to practice the full ML workflow: cleaning, feature engineering, modeling, evaluation, and clear communication. Be curious, be respectful, and have fun!