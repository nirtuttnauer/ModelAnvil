const TOPICS = {
  billing: ['invoice shows a wrong amount', 'card was charged twice', 'refund has not arrived', 'receipt is missing'],
  bugs: ['app crashes on start', 'export button does nothing', 'screen stays blank', 'search returns an error'],
  other: ['please update my address', 'which plan includes training', 'thanks for the quick help', 'when does the office open'],
};
const PRODUCTS = ['Aster', 'Birch', 'Cedar', 'Dahlia', 'Elm', 'Fern', 'Ginkgo', 'Hazel', 'Iris', 'Juniper'];
const CITIES = ['Haifa', 'Lisbon', 'Oslo', 'Lima', 'Kyoto', 'Quito', 'Turin'];

/** 200 labelled messages, no two alike, plus two labels spelled differently and one pair that contradicts itself. */
export function tickets(): string {
  const labels = Object.keys(TOPICS) as (keyof typeof TOPICS)[];
  const rows = Array.from({ length: 200 }, (_, n) => {
    const label = labels[n % 3];
    return [`${PRODUCTS[n % 10]} ${CITIES[n % 7]} order ${1000 + n} ticket ${5000 + 7 * n}: ${TOPICS[label][n % 4]}`, label];
  });
  rows.push(['Delivery came to the wrong door in Porto', 'Billing'], ['Two discounts missing from order 77', 'Billing']);
  rows.push(['Password reset mail never comes', 'bugs'], ['Password reset mail never comes', 'other']);
  return ['Ticket,Team', ...rows.map(row => row.join(','))].join('\n');
}
