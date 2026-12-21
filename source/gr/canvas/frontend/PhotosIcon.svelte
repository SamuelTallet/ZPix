<!-- Fanned photos: a beach at sunset and a landscape. -->
<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="100%" viewBox="9.3 14.3 41.7 37.8">
  <defs>
    <clipPath id="canvas-photos-clip">
      <rect x="-16" y="-11" width="32" height="22" rx="0.5" />
    </clipPath>
    <g id="canvas-photos-hills">
      <circle cx="-14" cy="16" r="12" fill="#56b65b" />
      <circle cx="0" cy="17" r="13" fill="#66c763" />
      <circle cx="15" cy="15" r="14" fill="#7be161" />
    </g>
  </defs>

  <!-- Beach at sunset. -->
  <g transform="translate(29 36.5) rotate(9)">
    <rect x="-17.2" y="-12.2" width="34.4" height="24.4" rx="1" fill="#f2f3fa" />
    <g clip-path="url(#canvas-photos-clip)">
      <rect x="-16" y="-11" width="32" height="22" fill="#ff9e7a" />
      <circle cx="-11" cy="3" r="3.5" fill="#ffd166" />
      <rect x="-16" y="3" width="32" height="8" fill="#3a8fd9" />
      <g fill="#8cc8ff">
        <rect x="-14" y="4.5" width="6" height="0.8" rx="0.4" />
        <rect x="-12.5" y="6.2" width="3" height="0.8" rx="0.4" />
      </g>
      <ellipse cx="4" cy="15" rx="18" ry="6.5" fill="#f2d29b" />
    </g>
  </g>

  <!-- Landscape. -->
  <g transform="translate(31.8 29) rotate(-6)">
    <rect x="-17.2" y="-12.2" width="34.4" height="24.4" rx="1" fill="#f2f3fa" />
    <g clip-path="url(#canvas-photos-clip)">
      <rect x="-16" y="-11" width="32" height="22" fill="#52b2ff" />
      <circle cx="-4" cy="-4" r="2.5" fill="#ffcb57" />
      <g fill="#e6e6f6">
        <circle cx="-15" cy="-1" r="4" />
        <circle cx="-10" cy="0" r="3" />
        <circle cx="10.5" cy="-6.8" r="1.2" />
        <circle cx="12.2" cy="-7.2" r="1.6" />
        <rect x="9.3" y="-6.6" width="6" height="1.6" rx="0.8" />
      </g>
      <use href="#canvas-photos-hills" />
    </g>
  </g>
</svg>
