from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import pandas as pd

Base = declarative_base()

class Review(Base):
    __tablename__ = 'reviews'
    id = Column(Integer, primary_key=True)
    user_id = Column(String(100))
    product_name = Column(String(200))
    review_text = Column(Text)
    rating = Column(Integer)
    sentiment = Column(String(20))
    confidence = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)

DATABASE_URL = 'postgresql://postgres:0123@localhost:5433/beauty_reviews'

engine = create_engine(DATABASE_URL)
Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)

def add_review(user_id, product_name, review_text, rating, sentiment, confidence):
    session = Session()
    review = Review(
        user_id=str(user_id),
        product_name=str(product_name),
        review_text=str(review_text),
        rating=int(rating),
        sentiment=str(sentiment),
        confidence=float(confidence)
    )
    session.add(review)
    session.commit()
    session.close()

def get_all_reviews_df():
    return pd.read_sql("SELECT * FROM reviews", engine)

def get_product_stats():
    return pd.read_sql("""
        SELECT 
            product_name,
            COUNT(*) as review_count,
            ROUND(AVG(rating), 2) as avg_rating,
            ROUND(SUM(CASE WHEN sentiment = 'позитивный' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) as positive_pct
        FROM reviews
        GROUP BY product_name
        ORDER BY avg_rating DESC
    """, engine)

def get_all_text():
    df = pd.read_sql("SELECT review_text FROM reviews", engine)
    return ' '.join(df['review_text'].dropna())

def get_rating_distribution():
    df = pd.read_sql("SELECT rating, COUNT(*) as count FROM reviews GROUP BY rating ORDER BY rating", engine)
    return dict(zip(df['rating'], df['count']))

def get_daily_stats():
    df = pd.read_sql("""
        SELECT DATE(created_at) as date, COUNT(*) as count 
        FROM reviews 
        GROUP BY DATE(created_at) 
        ORDER BY date
    """, engine)
    return df