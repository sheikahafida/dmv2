import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class ImputasiBMI(BaseEstimator, TransformerMixin):
    def __init__(self, batas_usia=None, label_usia=None):
        self.batas_usia = batas_usia
        self.label_usia = label_usia

    def fit(self, X, y=None):
        data = X.copy()

        batas_usia = self.batas_usia
        if batas_usia is None:
            batas_usia = [0, 2, 5, 12, 18, 30, 45, 60, float('inf')]

        label_usia = self.label_usia
        if label_usia is None:
            label_usia = ['0 - <2', '2 - <5', '5 - <12', '12 - <18',
                          '18 - <30', '30 - <45', '45 - <60', '60+']

        data['kelompok_usia'] = pd.cut(
            data['age'],
            bins=batas_usia,
            labels=label_usia,
            right=False,
            include_lowest=True
        )

        # Median BMI berdasarkan gender dan kelompok usia
        self.median_bmi_ = (
            data.groupby(['gender', 'kelompok_usia'], observed=True)['bmi'].median()
        )

        # Median gender dan median keseluruhan sebagai nilai cadangan
        self.median_gender_ = data.groupby('gender')['bmi'].median()
        self.median_umum_ = data['bmi'].median()

        self.batas_usia_ = batas_usia
        self.label_usia_ = label_usia

        return self

    def transform(self, X):
        data = X.copy()

        data['kelompok_usia'] = pd.cut(
            data['age'],
            bins=self.batas_usia_,
            labels=self.label_usia_,
            right=False,
            include_lowest=True
        )

        pasangan = list(zip(data['gender'], data['kelompok_usia']))
        nilai_median = pd.Series(pasangan, index=data.index).map(self.median_bmi_)

        # Jika median kelompok tidak tersedia, gunakan median gender
        median_gender = data['gender'].map(self.median_gender_)
        nilai_median = nilai_median.fillna(median_gender).fillna(self.median_umum_)

        data['bmi'] = data['bmi'].fillna(nilai_median)
        data.drop(columns=['kelompok_usia'], inplace=True)

        return data
