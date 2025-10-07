--Studenteninformationen

create table studenten(
Studenten_ID serial primary key
Vorname varchar(40),
Nachname varchar(40),
Geburtsdatum Date not null,
Kurs varchar(40),
Anmeldedatum date not null,
Gebuer Numeric (8,2)

Constraint studentid_notmin check (Studenten_ID<0),
Constraint gebuer_notmin check (gebuer<0),

)


--Kursinformationen
create table Kurs(
Kurs_ID serial primary key
Studenten_ID integer references studenten(Studenten_ID) ON DELETE CASCADE,
Kursname varchar(40),
Dozent varchar(40),
Kursbeginn Date not null,
Kursende Date not null,
)

--Anwesenheit
create table Anwesenheit(
Anwesenheit_ID serial primary key,
Kurs_ID integer references Kurs(Kurs_ID) ON DELETE CASCADE,
Studenten_ID integer references studenten(Studenten_ID) ON DELETE CASCADE,
datum date not null,
status varchar(40) check (status in ('Anwesend', 'Abwesend', 'Entschuldigt'))

)


--Zahlung
create table Zahlung(
Transaktions_ID serial primary key
Studenten_ID integer references studenten(Studenten_ID) ON DELETE CASCADE,
Kurs_ID integer references Kurs(Kurs_ID) ON DELETE CASCADE,
Datum_der_Zahlung Date,
Betrag_zu_bezahlen numeric (8,2) ,
Betrag_bezahlt numeric(8,2),
Betrag__noch_offen numeric(8,2) generated always as (Betrag_zu_bezahlen - Betrag_bezahlt) stored,
status varchar(40) check (status in ('Bezahlt', 'Offen'))

)

--Bewertung
create table Leistung(
Leistung_ID serial primary key,
Kurs_ID integer references Kurs(Kurs_ID) ON DELETE CASCADE,
Studenten_ID integer references studenten(Studenten_ID) ON DELETE CASCADE,
Datum_der_bewertung date,
Bewertung integer check (Bewertung in ('1.0','1,3', '1.7','2.0', '2.3','2.7','3.0','3.3','3.7','4.0'))

)

insert into studenten(Studenten_ID,Vorname,Nachname, Geburtsdatum, Kurs, Anmeldedatum, Gebuer)
values
(567, 'Bernd', 'Schneider', 05.05.1990, 'Leverkusen 101', 29.09.2025, 999.00)
(123, 'Michael', 'Ballack', 28.09.1985, 'Bayern 101', 29.09.2025, 1999.99)

insert into kurs(Kurs_ID, Studenten_ID, Kursname, Dozen, Kursbeginn, Kursende)
values
(1904, 567, 'Leverkusen 101', 'Rudi Völler', 01.10.2025, 15.01.2026)
(1990, 123, 'Bayern 101', 'Uli Hoeness',01.10.2025,15.01.2026 )

insert into Anwesenheit(Anwesenheit_ID, Kurs_ID, Studenten_ID, datum, status)
values
(1 , 1904, 567, 01.10.2025, 'Anwesend')
(2, 1990, 123, 01.10.2025,'Anwesend' )


insert into Zahlung(Transaktions_ID, Studenten_ID, Kurs_ID, Datum_der_Zahlung, Betrag_zu_bezahlen,Betrag_bezahlt,Betrag_noch_offen,status )
values
(001 , 567, 1904, 29.09.2025, 999.00, 999.00, , 'Bezahlt')
(002 , 123, 1990, 29.09.2025, 1999.99, 1999.99, , 'Bezahlt')



insert into Leistung(Leistung_ID, Kurs_ID, Studenten_ID, Datum_der_bewertung, Bewertung)
values
(001 , 1904, 567, 01.10.2025, 2.0)
(002 , 1990, 123, 01.10.2025, 2.3)
