// Konto: Buchungen werden im Browser des Handys gespeichert (localStorage).
// Beträge werden intern in Cent gerechnet, damit keine Rundungsfehler entstehen (0,1 + 0,2 ...).

import { WERTE } from "./erkennung.js?v=5";

const SPEICHER_SCHLUESSEL = "cashcount_konto_v1";

function lesen() {
  try {
    return JSON.parse(localStorage.getItem(SPEICHER_SCHLUESSEL)) || [];
  } catch {
    return [];
  }
}

function schreiben(buchungen) {
  localStorage.setItem(SPEICHER_SCHLUESSEL, JSON.stringify(buchungen));
}

export function buchungen() {
  return lesen();
}

/** Kontostand in Cent. */
export function kontostand() {
  return lesen().reduce((s, b) => s + b.betragCent, 0);
}

/**
 * Neue Buchung. betragCent: positiv = Einzahlung, negativ = Ausgabe.
 * scheine: {klasse: anzahl} bei Einzahlungen, sonst null.
 */
export function buchen(art, beschreibung, betragCent, scheine) {
  const alle = lesen();
  const stand = alle.reduce((s, b) => s + b.betragCent, 0) + betragCent;
  const buchung = {
    zeit: new Date().toISOString(),
    art,
    beschreibung,
    scheine,
    betragCent,
    standCent: stand,
  };
  alle.push(buchung);
  schreiben(alle);
  return buchung;
}

export function zuruecksetzen() {
  localStorage.removeItem(SPEICHER_SCHLUESSEL);
}

/** 1250 -> "12,50" */
export function euro(cent) {
  const vorzeichen = cent < 0 ? "-" : "";
  const betrag = Math.abs(cent);
  const euroTeil = Math.floor(betrag / 100).toLocaleString("de-DE");
  return `${vorzeichen}${euroTeil},${String(betrag % 100).padStart(2, "0")}`;
}

/** "12,50" / "12.5" / "12" -> 1250. Gibt null zurück, wenn es keine gültige Zahl ist. */
export function centAusText(text) {
  const sauber = String(text).replace(/€|\s/g, "").replace(",", ".");
  if (!/^\d+(\.\d{1,2})?$/.test(sauber)) return null;
  return Math.round(parseFloat(sauber) * 100);
}

/** CSV wie in der Desktop-App (Semikolon, Komma als Dezimalzeichen -> passt zu deutschem Excel). */
export function csv() {
  const klassen = Object.keys(WERTE);
  const kopf = ["Datum", "Uhrzeit", "Art", "Beschreibung",
    ...klassen.map((k) => `${WERTE[k]} €`), "Betrag (€)", "Kontostand (€)"];
  const zeilen = lesen().map((b) => {
    const d = new Date(b.zeit);
    return [
      d.toLocaleDateString("de-DE", { day: "2-digit", month: "2-digit", year: "numeric" }),
      d.toLocaleTimeString("de-DE"),
      b.art,
      b.beschreibung,
      ...klassen.map((k) => (b.scheine ? b.scheine[k] ?? "" : "")),
      euro(b.betragCent).replace(/\./g, ""),
      euro(b.standCent).replace(/\./g, ""),
    ];
  });
  const maskieren = (wert) => {
    const s = String(wert);
    return /[;"\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return "﻿" + [kopf, ...zeilen].map((z) => z.map(maskieren).join(";")).join("\r\n") + "\r\n";
}
