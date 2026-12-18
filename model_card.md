# Model Card

## Model Details

For this project, I trained a Random Forest classifier to predict
whether someone earns more than $50,000 a year. The model returns
one of two results: >50K or <=50K.

I used scikit-learn with 200 trees and set random_state to 42
to make the training reproducible. I also created a FastAPI
application so the model can receive data and return a prediction.

## Intended Use

This is an educational project. My goal was to practice building
a machine learning pipeline, testing it, and making predictions
through an API.

The model should not be used to make decisions about employment,
loans, benefits, or access to services.

## Training Data

I used census.csv from the project starter repository. It contains
32,561 records, with 14 input features and a salary label.

There are 24,720 records labeled <=50K and 7,841 labeled >50K.
The features include age, education, occupation, and weekly
working hours.

I used 80% of the records for training. Before training, I removed
extra spaces from the column names and text values. I used
one-hot encoding for categorical features and converted the
salary labels to 0 and 1.

The encoders were fitted on the training data and saved for
use with the test data and API.

## Evaluation Data

I used the remaining 20% of the records to evaluate the model.
The split was stratified by salary to keep similar proportions
of both income groups in the training and test sets.

I also checked performance for each category present in the
test data across the eight categorical features. These results,
along with the number of records in each group, are saved in
slice_output.txt.

## Metrics

I measured precision, recall, and F1 for the >50K class.
The test results were:

- Precision: 0.7338
- Recall: 0.6365
- F1: 0.6817

About 73% of the people the model predicted as earning above
$50,000 actually had that label. The model identified about
64% of all people in the test set who earned above $50,000.

The lower recall shows that the model missed some higher-income
records. There is still room to improve its predictions.

## Ethical Considerations

The dataset includes race and sex, along with other personal
characteristics. Income patterns in the data may reflect existing
inequalities, and the model could carry those patterns into
its predictions.

Checking performance across groups is useful, but it does not
prove the model is fair. Predictions from this project should
not be used to judge a person's abilities or opportunities.

## Caveats and Recommendations

The dataset has more <=50K records than >50K records. This
imbalance is one reason to look at precision, recall, and F1
rather than relying only on accuracy.

Some groups in the slice report contain very few records.
Their scores should be interpreted carefully. The code reports
zero when a metric is undefined.

The evaluation uses a held-out portion of the same dataset.
It does not show how well the model would work with newer
data or a different population. The income threshold also
does not account for differences in living costs.

My next steps would be to compare other models, tune the model
settings, and review the groups where performance is weaker.
Any real-world use would need further evaluation.