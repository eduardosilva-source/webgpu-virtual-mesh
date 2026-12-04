import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    port: 5173,
    proxy: {
      '/static-assets': 'http://127.0.0.1:4173',
      '/assets': 'http://127.0.0.1:4173',
      '/report': 'http://127.0.0.1:4173',
    },
  },
  build: {
    target: 'es2022',
    outDir: 'dist',
    sourcemap: true,
  },
});
