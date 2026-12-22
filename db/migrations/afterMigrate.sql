-- Verify the app-facing PostgreSQL projection while running the deployment.
SELECT id, name, category, sub_category, address, postal_code,
       website, phone, email, social_media, latitude, longitude
FROM "${restaurantSchema}"."${restaurantTable}"
LIMIT 0;
