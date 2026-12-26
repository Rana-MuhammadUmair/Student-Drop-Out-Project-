# Data sources and licence

| File | Dataset | Copy used here |
|---|---|---|
| dropout.csv | UCI 697, Predict Students' Dropout and Academic Success (Realinho et al., doi:10.24432/C5MC89) | github.com/hamzaezzine/Predict-students-dropout-and-academic-success-using-machine-learning-algorithms |
| student-mat.csv, student-por.csv | UCI 320, Student Performance (Cortez, doi:10.24432/C5TG7T) | github.com/sachanganesh/student-performance-prediction |

UCI publishes both under CC BY 4.0.

**Difference from the official dropout file:** this copy has 34 features, not 36 ("Admission grade" and
"Previous qualification (grade)" are absent) and re-numbers the category codes. For the final submission,
download the official `data.csv` from https://archive.ics.uci.edu/dataset/697 , save it as
`data/dropout_official.csv`, and run `python -m eduwarn.train` again. It is used automatically.
