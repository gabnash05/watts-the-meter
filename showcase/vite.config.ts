import { defineConfig } from 'vite'

export default defineConfig({
  build: {
    // Keep the showcase's small font set in the stylesheet for older local servers.
    assetsInlineLimit: path => path.endsWith('.woff2') ? true : undefined,
  },
  server: { proxy: { '/api': 'http://127.0.0.1:8765' } },
})
