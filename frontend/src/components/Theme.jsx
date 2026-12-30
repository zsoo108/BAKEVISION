import React, {createContext, useContext, useEffect, useState} from 'react';

const ThemeContext = createContext(null);
const KEY = 'bakevision.theme';
export function ThemeProvider({children}) {
  const [theme, setTheme] = useState(() => {
    try { return localStorage.getItem(KEY) === 'dark' ? 'dark' : 'light'; }
    catch { return 'light'; }
  });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem(KEY, theme); } catch { /* unavailable storage still allows switching */ }
  }, [theme]);
  return <ThemeContext.Provider value={{theme, toggle: () => setTheme(t => t === 'light' ? 'dark' : 'light')}}>{children}</ThemeContext.Provider>;
}
export const useTheme = () => useContext(ThemeContext);
export function ThemeButton() {
  const {theme, toggle} = useTheme();
  return <button className="theme-toggle" onClick={toggle} aria-label={theme === 'light' ? '다크 모드로 전환' : '라이트 모드로 전환'} title={theme === 'light' ? '다크 모드' : '라이트 모드'}>
    <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">{theme === 'light' ? <path d="M20.8 14A9 9 0 0 1 10 3.2 9 9 0 1 0 20.8 14Z"/> : <><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/></>}</svg>
  </button>;
}
