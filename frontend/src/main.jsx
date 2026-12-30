import React from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter } from 'react-router-dom';
import App from './App';
import './style.css';
import { ThemeProvider } from './components/Theme';
createRoot(document.getElementById('root')).render(<ThemeProvider><BrowserRouter><App /></BrowserRouter></ThemeProvider>);
