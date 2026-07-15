import { useEffect, useState } from 'react';

/** Returns `value` delayed by `ms`. Used for search-box query params so we
 *  don't refetch on every keystroke. */
export function useDebounced<T>(value: T, ms: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setDebounced(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return debounced;
}
