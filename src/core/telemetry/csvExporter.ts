/**
 * Phase 5 — CSV export (tick_log.csv / summary_benchmark.csv).
 *
 * Pure string building (no fs), so it is usable from Node scripts and tests.
 * The exporter is strict: a NaN / Infinity / undefined cell throws, which
 * enforces the "CSV tanpa NaN" requirement at the source instead of hiding a
 * broken metric behind an empty cell.
 */

export type CsvValue = number | string | boolean;
export type CsvRow = Record<string, CsvValue>;

export class CsvExportError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'CsvExportError';
  }
}

/** Significant digits kept for floating-point cells (enough for us / cm precision). */
export const CSV_SIGNIFICANT_DIGITS = 10;

export function formatCsvNumber(v: number): string {
  if (!Number.isFinite(v)) throw new CsvExportError(`non-finite value ${v}`);
  if (Number.isInteger(v)) return String(v);
  const s = Number(v.toPrecision(CSV_SIGNIFICANT_DIGITS)).toString();
  return s === '-0' ? '0' : s;
}

export function escapeCsvString(s: string): string {
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function formatCsvCell(v: CsvValue | undefined | null, column = '?'): string {
  if (v === undefined || v === null) throw new CsvExportError(`missing value for column "${column}"`);
  if (typeof v === 'boolean') return v ? '1' : '0';
  if (typeof v === 'number') {
    try {
      return formatCsvNumber(v);
    } catch (e) {
      throw new CsvExportError(`column "${column}": ${(e as Error).message}`);
    }
  }
  return escapeCsvString(v);
}

export function csvHeader(columns: readonly string[]): string {
  return columns.map(escapeCsvString).join(',');
}

export function csvLine(row: CsvRow, columns: readonly string[]): string {
  return columns.map((c) => formatCsvCell(row[c], c)).join(',');
}

/** Whole table as one string (header + rows, '\n' line endings, trailing newline). */
export function toCsv(rows: readonly CsvRow[], columns?: readonly string[]): string {
  const cols = columns ?? (rows[0] ? Object.keys(rows[0]) : []);
  const lines = [csvHeader(cols), ...rows.map((r) => csvLine(r, cols))];
  return `${lines.join('\n')}\n`;
}

/**
 * Incremental CSV builder for large logs: fixes the column set on the first
 * row (or explicitly) and hands back complete lines to append to a stream.
 */
export class CsvStream {
  private cols: string[] | null;
  private headerSent = false;

  /** `headerWritten`: the target already holds a header (appending to an existing file). */
  constructor(columns?: readonly string[], headerWritten = false) {
    this.cols = columns ? [...columns] : null;
    this.headerSent = headerWritten && this.cols !== null;
  }

  get columns(): readonly string[] {
    return this.cols ?? [];
  }

  /** Returns the text to append for these rows (header included the first time). */
  push(rows: readonly CsvRow[]): string {
    if (rows.length === 0 && this.headerSent) return '';
    if (!this.cols) {
      if (rows.length === 0) return '';
      this.cols = Object.keys(rows[0]);
    }
    const parts: string[] = [];
    if (!this.headerSent) {
      parts.push(csvHeader(this.cols));
      this.headerSent = true;
    }
    for (const r of rows) {
      for (const k of Object.keys(r)) {
        if (!this.cols.includes(k)) throw new CsvExportError(`unexpected column "${k}"`);
      }
      parts.push(csvLine(r, this.cols));
    }
    return parts.length ? `${parts.join('\n')}\n` : '';
  }
}

/** Minimal RFC 4180 parser (used by tests and to reload results). */
export function parseCsv(text: string): Record<string, string>[] {
  const rows: string[][] = [];
  let field = '';
  let row: string[] = [];
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else inQuotes = false;
      } else field += ch;
    } else if (ch === '"') inQuotes = true;
    else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
    } else field += ch;
  }
  if (field.length || row.length) {
    row.push(field);
    rows.push(row);
  }
  const [header, ...body] = rows.filter((r) => !(r.length === 1 && r[0] === ''));
  if (!header) return [];
  return body.map((r) => Object.fromEntries(header.map((h, i) => [h, r[i] ?? ''])));
}
