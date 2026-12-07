/**
 * Area catalogs keep all four languages of a message on one line: [English, Hebrew, Spanish, German].
 * `column(rows, n)` turns them into one language's catalog; en.ts and the other catalogs spread these in.
 */
export type Row = readonly [en: string, he: string, es: string, de: string];
export type Rows = Record<string, Row>;

export function column<R extends Rows>(rows: R, index: 0 | 1 | 2 | 3): { [K in keyof R]: string } {
  return Object.fromEntries(Object.entries(rows).map(([key, row]) => [key, row[index]])) as { [K in keyof R]: string };
}
