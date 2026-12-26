import { useEffect, useState } from "react";

export interface Route {
  path: string;
  params: URLSearchParams;
}

export function parseHash(): Route {
  const raw = location.hash.slice(1) || "/";
  const question = raw.indexOf("?");
  const path = question === -1 ? raw : raw.slice(0, question);
  const query = question === -1 ? "" : raw.slice(question + 1);
  return { path, params: new URLSearchParams(query) };
}

export function useRoute(): Route {
  const [route, setRoute] = useState(parseHash);
  useEffect(() => {
    const onChange = () => setRoute(parseHash());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

export function href(path: string, params: Record<string, string> = {}): string {
  const query = new URLSearchParams(params).toString();
  return `#${path}${query ? `?${query}` : ""}`;
}

/** Update a param within the current page, keeping every other param. */
export function setParam(
  route: Route,
  name: string,
  value: string,
  options: { replace?: boolean } = {},
): void {
  const params = new URLSearchParams(route.params);
  params.set(name, value);
  const hash = `#${route.path}?${params.toString()}`;
  if (options.replace) {
    if (location.hash !== hash) location.replace(hash);
  } else {
    location.hash = hash;
  }
}
