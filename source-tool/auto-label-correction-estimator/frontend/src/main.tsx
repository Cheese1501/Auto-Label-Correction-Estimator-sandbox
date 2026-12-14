import { createRoot } from 'react-dom/client'
import '@fontsource/be-vietnam-pro/400.css'
import '@fontsource/be-vietnam-pro/500.css'
import '@fontsource/be-vietnam-pro/600.css'
import '@fontsource/be-vietnam-pro/700.css'
import '@fontsource-variable/bricolage-grotesque/index.css'
import './studio/styles/tokens.css'
import './studio/styles/base.css'
import App from './App'

// Apply the stored theme before the first paint (no flash of the wrong theme).
document.documentElement.dataset.theme = localStorage.getItem('alce-studio-theme') === 'light' ? 'light' : 'dark'
createRoot(document.getElementById('root')!).render(<App />)
