from sklearn.feature_extraction.text import CountVectorizer

ulasan = ["Makanan sedap dan servis pantas", "Servis lambat"]

pengira = CountVectorizer()
nombor = pengira.fit_transform(ulasan)

print(pengira.get_feature_names_out())
print(nombor.toarray())