INSERT INTO public.restaurants (name, category, sub_category, address, latitude, longitude)
SELECT sample.name, sample.category, sample.sub_category, sample.address, sample.latitude, sample.longitude
FROM (VALUES
    ('Amber Noodle House', 'Restaurant', ARRAY['Noodle Soup'], 'Street 240, Daun Penh', 11.5637, 104.9301),
    ('Lotus Coffee', 'Cafe', ARRAY['Coffee'], 'Street 63, BKK1', 11.5502, 104.9254)
) AS sample(name, category, sub_category, address, latitude, longitude)
WHERE NOT EXISTS (
    SELECT 1 FROM public.restaurants existing
    WHERE existing.name = sample.name AND existing.address = sample.address
);
