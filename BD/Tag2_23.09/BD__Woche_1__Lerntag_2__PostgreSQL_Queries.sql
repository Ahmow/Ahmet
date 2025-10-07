-- dvdrental_example_queries.sql


-- INSERT – Neue Zeile einfügen
INSERT INTO customer (store_id, first_name, last_name, email, address_id, active, create_date)
VALUES (2, 'Max', 'Mustermann', 'max.mustermann@example.com', 1, 1, NOW());

SELECT *
FROM customer;

-- SELECT INTO
-- Erstellt eine neue Tabelle mit allen Kunden aus der Stadt 'Salzburg'
SELECT
    c.customer_id,
    c.first_name,
    c.last_name,
    c.email,
    a.address,
    ci.city
INTO salz_customers
FROM customer c
JOIN address a ON c.address_id = a.address_id
JOIN city ci ON a.city_id = ci.city_id
WHERE ci.city = 'Salzburg';

-- =========================
-- Grouping
-- =========================

-- 3a. GROUP BY – Anzahl der Filme pro Bewertung (rating)
SELECT rating, COUNT(*) AS film_count
FROM film
GROUP BY rating
ORDER BY film_count DESC;

-- Durchschnittliche Filmlänge pro Bewertung
SELECT rating, ROUND(AVG(length), 2) AS avg_length
FROM film
GROUP BY rating
ORDER BY avg_length DESC;

-- 3b. GROUPING SETS – Anzahl der Filme pro Rating und Jahr, plus Gesamtsumme
SELECT rating, release_year, COUNT(*) AS film_count
FROM film
GROUP BY GROUPING SETS (
    (rating, release_year),
    (rating),
    (release_year),
    ()
)
ORDER BY rating, release_year;

SELECT rating, release_year, COUNT(*) AS film_count
FROM film
GROUP BY GROUPING SETS (
    (rating, release_year),
	(rating)
)
ORDER BY rating, release_year;

SELECT rating, release_year, COUNT(*) AS film_count
FROM film
GROUP BY rating, release_year
ORDER BY rating, release_year;

-- 3c. ROLLUP – Umsätze pro Mitarbeiter, mit Zwischensummen
SELECT staff_id, DATE(payment_date) AS tag, SUM(amount) AS umsatz
FROM payment
GROUP BY ROLLUP (staff_id, DATE(payment_date))
ORDER BY staff_id, tag;

-- 3d. CUBE – Anzahl der Zahlungen pro Mitarbeiter und Kunde, mit allen Kombinationen
SELECT staff_id, customer_id, COUNT(*) AS zahlungen
FROM payment
GROUP BY CUBE (staff_id, customer_id)
ORDER BY staff_id NULLS LAST, customer_id NULLS LAST;


-- =========================
-- Sorting
-- =========================

-- ORDER BY – Kunden alphabetisch sortieren
SELECT first_name, last_name, email
FROM customer
ORDER BY last_name ASC, first_name ASC;

-- Top 10 Filme mit der längsten Laufzeit
SELECT film_id, title, length
FROM film
ORDER BY length DESC
LIMIT 10;

-- Anzahl der Zahlungen pro Zahlungsdatum (nur aus payment)
SELECT DATE(payment_date) AS tag, COUNT(*) AS payment_count
FROM payment
GROUP BY DATE(payment_date)
ORDER BY tag DESC
LIMIT 10;

-- Gesamtumsatz pro Jahr (nur aus payment)
SELECT EXTRACT(MONTH FROM payment_date) AS monat, SUM(amount) AS umsatz
FROM payment
GROUP BY EXTRACT(MONTH FROM payment_date)
ORDER BY monat DESC;

-- 5. DELETE – Zahlungen vor 2006 löschen
DELETE FROM payment
WHERE payment_date < '2006-01-01';

-- =========================
-- Custom Function
-- =========================

CREATE OR REPLACE FUNCTION get_customer_full_name(customer_id integer)
RETURNS text AS $$
DECLARE
    full_name text;
BEGIN
    SELECT first_name || ' ' || last_name
    INTO full_name
    FROM customer
    WHERE customer.customer_id = get_customer_full_name.customer_id;

    RETURN full_name;
END;
$$ LANGUAGE plpgsql;

SELECT get_customer_full_name(1);

-- =========================
-- WHERE Clause with Operators
-- =========================

-- 1. Find all customers whose first name is 'Jamie'
SELECT customer_id, first_name, last_name
FROM customer
WHERE first_name = 'Jamie';

-- 2. Find customers whose first name is 'Jamie' AND last name is 'Rice'
SELECT customer_id, first_name, last_name
FROM customer
WHERE first_name = 'Jamie' AND last_name = 'Rice';

-- 3. Find customers whose last name is 'Rodriguez' OR first name is 'Adam'
SELECT customer_id, first_name, last_name
FROM customer
WHERE last_name = 'Rodriguez' OR first_name = 'Adam';

-- 4. Find customers whose first name is either 'Ann', 'Anne', or 'Annie'
SELECT customer_id, first_name
FROM customer
WHERE first_name IN ('Ann', 'Anne', 'Annie');

-- 5. Find customers whose first name starts with 'Ann'
SELECT customer_id, first_name
FROM customer
WHERE first_name LIKE 'Ann%';

-- 6. Find films released between 2005 and 2007
SELECT film_id, title, release_year
FROM film
WHERE release_year BETWEEN 2005 AND 2007;

-- 7. Find customers whose last name is not 'Smith'
SELECT customer_id, first_name, last_name
FROM customer
WHERE last_name <> 'Smith';

SELECT customer_id, first_name, last_name
FROM customer
WHERE NOT last_name = 'Smith';