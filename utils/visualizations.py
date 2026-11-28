import plotly.express as px

def category_chart(df):
    counts = df["category"].value_counts().rename_axis("Category").reset_index(name="Tickets")
    return px.bar(counts, x="Category", y="Tickets", color="Category", title="Tickets by category")

def priority_chart(df):
    order = ["High", "Medium", "Low"]
    counts = df["priority"].value_counts().reindex(order, fill_value=0).rename_axis("Priority").reset_index(name="Tickets")
    return px.pie(counts, names="Priority", values="Tickets", hole=0.55, title="Priority distribution")

def sentiment_chart(df):
    counts = df["sentiment"].value_counts().rename_axis("Sentiment").reset_index(name="Tickets")
    return px.pie(counts, names="Sentiment", values="Tickets", hole=0.55, title="Customer sentiment")
