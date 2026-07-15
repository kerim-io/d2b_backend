import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  base: '/admin/',
  build: { outDir: '../static/admin-ui', emptyOutDir: true },
  server: {
    proxy: {
      '/admin/api': 'http://localhost:8000',
      '/admin/login': 'http://localhost:8000',
      '/admin/logout': 'http://localhost:8000',
      '/ws': { target: 'ws://localhost:8000', ws: true },
      '/files': 'http://localhost:8000',
      '/static': 'http://localhost:8000',
    },
  },
});
