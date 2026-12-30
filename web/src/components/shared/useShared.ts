import { useQuery, type QueryKey, type UseQueryOptions } from '@tanstack/react-query';
import { sharedData } from '../../api/shared-data';

/** Show something from the shared copy, and keep it fresh while it is on screen. */
export function useShared<T, S = T, K extends QueryKey = QueryKey>(options: UseQueryOptions<T, Error, S, K>) {
  return useQuery(options, sharedData);
}
