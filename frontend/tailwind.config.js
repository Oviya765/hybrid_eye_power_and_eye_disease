/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        navy: '#062872',
        navyDeep: '#041C52',
        brand: '#1162F5',
        brandHover: '#0D4ED0',
        ice: '#F4F7FC',
        iceTint: '#E8F1FF',
        ink: '#0B1F4D',
        muted: '#526484',
        line: '#DCE5F2',
      },
    },
  },
  plugins: [],
};
