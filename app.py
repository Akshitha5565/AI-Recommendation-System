from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


app = Flask(__name__)


items = {

"Python Programming":
"python coding software development automation",

"Machine Learning":
"artificial intelligence machine learning models prediction",

"Web Development":
"html css javascript react website frontend",

"Data Science":
"data analytics visualization statistics python",

"Cyber Security":
"ethical hacking security network protection",

"Cloud Computing":
"aws cloud server deployment devops",

"Mobile App Development":
"android ios flutter application development",

"Database Management":
"sql mysql database storage backend",

"UI UX Design":
"design creativity user interface graphics",

"Blockchain":
"blockchain cryptocurrency smart contracts web3"

}


@app.route("/", methods=["GET","POST"])
def home():

    recommendations=[]

    if request.method=="POST":

        user_input=request.form["interest"]


        data=[user_input]+list(items.values())


        vectorizer=TfidfVectorizer()

        vectors=vectorizer.fit_transform(data)


        similarity=cosine_similarity(
            vectors[0:1],
            vectors[1:]
        )


        scores=list(
            zip(items.keys(), similarity[0])
        )


        scores.sort(
            key=lambda x:x[1],
            reverse=True
        )


        recommendations=scores[:5]


    return render_template(
        "index.html",
        recommendations=recommendations
    )


if __name__=="__main__":
    app.run(debug=True)