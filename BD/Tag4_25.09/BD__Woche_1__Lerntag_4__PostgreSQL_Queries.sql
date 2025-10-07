-- dvdrental_joins_examples.sql

-- 1. INNER JOIN
-- Zeigt alle Kunden mit ihren Zahlungen (nur Kunden mit mindestens einer Zahlung)
SELECT c.customer_id, c.first_name, c.last_name, p.amount, p.payment_date
FROM customer c
INNER JOIN payment p ON p.customer_id = c.customer_id;

-- 2. LEFT JOIN
-- Zeigt alle Filme und – falls vorhanden – deren Kategorie (alle Filme werden angezeigt)
SELECT f.title, c.name AS category
FROM film f
LEFT JOIN film_category fc ON f.film_id = fc.film_id
LEFT JOIN category c ON fc.category_id = c.category_id;

-- 3. CROSS JOIN
-- Erzeugt jede mögliche Kombination aus Sprache und Kategorie
SELECT l.name AS language, c.name AS category
FROM language l
CROSS JOIN category c;

-- 4. FULL JOIN
-- Zeigt alle Filme und alle Inventar-Einträge, auch wenn keine Zuordnung existiert
SELECT f.title, i.inventory_id
FROM film f
FULL JOIN inventory i ON f.film_id = i.film_id;

-- 5. SELF JOIN
-- Findet Paare von Kunden, die in derselben Stadt wohnen (jedes Paar nur einmal)
SELECT 
    c1.first_name || ' ' || c1.last_name AS customer1,  -- Name des ersten Kunden
    c2.first_name || ' ' || c2.last_name AS customer2,  -- Name des zweiten Kunden
    ci.city                                            
FROM 
    customer c1
    -- Verbinde c1 mit seiner Adresse
    JOIN address a1 ON c1.address_id = a1.address_id
    -- Hole die Stadt zu dieser Adresse
    JOIN city ci ON a1.city_id = ci.city_id
    -- Verbinde die Stadt erneut mit Adressen (für den zweiten Kunden)
    JOIN address a2 ON ci.city_id = a2.city_id
    -- Verbinde die zweite Adresse mit einem zweiten Kunden
    JOIN customer c2 ON a2.address_id = c2.address_id
WHERE 
    c1.customer_id > c2.customer_id;  -- Verhindert doppelte und "selbst"-Paare

/*
ERKLÄRUNG:
- Die Abfrage erstellt alle möglichen Paare von Kunden (c1, c2), die in derselben Stadt wohnen.
- Durch die Bedingung c1.customer_id < c2.customer_id wird jedes Paar nur einmal angezeigt
  (z.B. "Anna & Peter" aber nicht "Peter & Anna" und nie "Anna & Anna").
- Praktisch für Analysen, z.B. um zu sehen, welche Kunden sich potenziell kennen könnten.
*/


CREATE TABLE IF NOT EXISTS kunden (
    kunden_id SERIAL PRIMARY KEY,
    name VARCHAR(100)
);

CREATE TABLE IF NOT EXISTS bestellungen (
    bestellung_id SERIAL PRIMARY KEY,
    kunden_id INTEGER REFERENCES kunden(kunden_id),
    bestelldatum DATE
);

CREATE TABLE IF NOT EXISTS produkte (
    produkt_id SERIAL PRIMARY KEY,
    name VARCHAR(100) NOT NULL
);

CREATE TABLE IF NOT EXISTS mitarbeiter (
    mitarbeiter_id SERIAL PRIMARY KEY,
    email VARCHAR(255) UNIQUE
);

CREATE TABLE IF NOT EXISTS artikel (
    artikel_id SERIAL PRIMARY KEY,
    lagerbestand INTEGER DEFAULT 0
);

-- Ein Artikel mit explizit angegebenem Lagerbestand
INSERT INTO artikel (lagerbestand) VALUES (25);

-- Ein Artikel ohne Angabe des Lagerbestands (Default-Wert 0 wird verwendet)
INSERT INTO artikel DEFAULT VALUES;

-- Ein weiterer Artikel mit Lagerbestand 100
INSERT INTO artikel (lagerbestand) VALUES (100);

ALTER TABLE artikel
ALTER COLUMN lagerbestand DROP DEFAULT;


-- INDEX
-- 1. Einfacher Index auf der Spalte last_name der Tabelle customer
CREATE INDEX idx_customer_last_name ON customer(last_name);

-- Suche nach Kunden mit bestimmtem Nachnamen (nutzt idx_customer_last_name)
EXPLAIN SELECT * FROM customer WHERE last_name = 'SMITH';

/*
EXPLAIN-Ausgabe
PostgreSQL verwendet den Index idx_customer_last_name, um effizient nach dem Nachnamen 
"SMITH" zu suchen, statt die gesamte Tabelle zu durchsuchen.

cost=0.29..8.50
Schätzung der Kosten für die Ausführung des Plans. Der erste Wert ist der Startwert, 
der zweite der Endwert.

rows=1
PostgreSQL schätzt, dass ein Datensatz gefunden wird.

width=100
Die durchschnittliche Größe (in Byte) eines zurückgegebenen Datensatzes.

Index Cond: (last_name = 'SMITH'::text)
Die Bedingung, die für den Index-Scan verwendet wird.
*/
DROP INDEX idx_customer_last_name;
DROP INDEX idx_last_name;

-- 2. Zusammengesetzter Index auf den Spalten store_id und last_name der Tabelle customer
CREATE INDEX idx_customer_store_last_name ON customer(store_id, last_name);

-- Suche nach Kunden eines bestimmten Stores mit Nachnamen (nutzt idx_customer_store_last_name)
EXPLAIN SELECT * FROM customer WHERE store_id = 1 AND last_name = 'DOE';

-- 3. Index auf der Spalte rental_date der Tabelle rental
CREATE INDEX idx_rental_rental_date ON rental(rental_date);

-- Suche nach allen Ausleihen an einem bestimmten Tag (nutzt idx_rental_rental_date)
EXPLAIN SELECT * FROM rental WHERE rental_date = '2005-06-15 09:34:33';
