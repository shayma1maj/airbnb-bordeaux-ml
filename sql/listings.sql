-- Clean listings, with the same rules as the notebooks: active, a price between 15 and 1,000 euros, no duplicates.
CREATE OR REPLACE VIEW listings AS
WITH typed AS (
    SELECT
        id, host_id, room_type,
        -- districts inside Bordeaux, whole towns around it
        CASE WHEN neighbourhood_group_cleansed = 'Bordeaux' THEN neighbourhood_cleansed ELSE neighbourhood_group_cleansed END AS area,
        TRY_CAST(accommodates AS INTEGER) AS guests,
        TRY_CAST(replace(replace(price, '$', ''), ',', '') AS DOUBLE) AS price,
        TRY_CAST(minimum_nights AS INTEGER) AS minimum_nights,
        TRY_CAST(estimated_occupancy_l365d AS DOUBLE) AS nights,
        TRY_CAST(estimated_revenue_l365d AS DOUBLE) AS revenue,
        TRY_CAST(review_scores_rating AS DOUBLE) AS rating,
        TRY_CAST(number_of_reviews_ltm AS INTEGER) AS recent_reviews,
        row_number() OVER (PARTITION BY host_id, name, latitude, longitude ORDER BY id) AS copy
    FROM raw_listings
    WHERE price IS NOT NULL
)
SELECT id, host_id, room_type, coalesce(n.name, t.area) AS area, guests, price, nights, revenue, rating, recent_reviews
FROM typed AS t
LEFT JOIN area_names AS n ON n.lost_accents = t.area
WHERE copy = 1 AND price BETWEEN 15 AND 1000 AND minimum_nights <= 365 AND guests > 0;
