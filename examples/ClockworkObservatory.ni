"Clockwork Observatory" by Example Author

Chapter 1 - Directions and Regions

Spinward is a direction. Antispinward is a direction.
The opposite of Spinward is Antispinward.
The opposite of Antispinward is Spinward.
Understand "sp" as Spinward.
Understand "asp" as Antispinward.

The Observatory Grounds is a region.
The Dome Wing is a region. The Dome Wing is in the Observatory Grounds.
The Undercroft is a region.

The time of day is 11:35 PM.
The eclipse time is a time that varies. The eclipse time is 11:58 PM.

Chapter 2 - Geography, Doors, and Backdrops

The Dome Deck is a room in the Dome Wing. "A circular gallery beneath a ribbed iron dome. A rail track runs down into the vault below, and a maintenance chute opens spinward."
The Balcony is a room in the Observatory Grounds. "A wind-swept stone ledge overlooking the valley."
The Balcony is south of the Dome Deck.

The Gear Vault is a room in the Undercroft. "Great bronze cogs line the damp stone walls."
The Gear Vault is dark.
The Service Tunnel is a room in the Undercroft. "A low brick tunnel fitted with iron rails."
The Service Tunnel is dark.
The Service Tunnel is spinward from the Gear Vault.
The Relay Room is a room in the Undercroft. "Copper conduits hum along the arched ceiling."
The Relay Room is down from the Gear Vault.

The iron hatch is a closed openable lockable locked door. It is down from the Dome Deck and up from the Gear Vault.
The vault key is in the Balcony. The matching key of the iron hatch is the vault key.

The maintenance chute is an open unopenable door. It is spinward from the Dome Deck. Through it is the Service Tunnel.

The service door is a closed door. It is antispinward from the Relay Room and spinward from the Service Tunnel.

The starlit sky is a backdrop. It is in the Observatory Grounds. "Crisp winter constellations wheel overhead."
The cold draft is a backdrop. It is in the Gear Vault and the Service Tunnel. "A chill breeze carries the scent of machine oil."
The distant ticking is a backdrop. It is everywhere. "The main pendulum beats steadily behind the stonework."

Chapter 3 - Fixtures, Containers, Vehicles, and Light

The brass telescope is a supporter in the Dome Deck. It is fixed in place. "A tall refractor mounted on a swivel."
The focusing wheel is part of the brass telescope. "A knurled brass wheel beside the eyepiece."

The glass cabinet is a closed openable transparent container in the Dome Deck. "A clear case for precision lenses."
The locking pin is part of the glass cabinet. "A tiny steel pin at the latch."
The quartz lens is inside the glass cabinet. "A flawless disc of cut quartz."

The storm lantern is a device in the Dome Deck. "A hooded brass lantern."
It is switched on. It is lit.

The wall sconce is fixed in place in the Gear Vault. "A heavy iron lamp bracket bolted beside the gears."

The rail trolley is a vehicle in the Service Tunnel. "A low flatbed car resting on the iron rails."
The tool crate is inside the rail trolley. "A slatted pine crate."

The wooden bench is an enterable supporter in the Relay Room. "A sturdy oak bench bolted to the tiles."
The alignment lever is fixed in place in the Relay Room. "A counterweighted copper lever."
The ballast barrel is in the Dome Deck. It is pushable between rooms. "A strapped oak barrel filled with sand."

Chapter 4 - Rules, Timers, and Ending

The dome aligned is a truth state that varies. The dome aligned is false.

When play begins:
	let R be the best route from the Dome Deck to the Relay Room, using even locked doors;
	say "Your pocket chart notes the shortest path to the Relay Room starts [R].".

Before going nowhere from the Balcony:
	say "Only a sheer drop lies beyond the stone railing." instead.

Rule for printing the description of a dark room:
	say "Pitch darkness fills the undercroft. You will need a light to see.".

After switching on the storm lantern:
	now the storm lantern is lit;
	say "The storm lantern flares back to life.".

After switching off the storm lantern:
	now the storm lantern is unlit;
	say "You shutter the storm lantern, plunging your hand into shadow.".

Instead of switching on the wall sconce:
	now the Gear Vault is lighted;
	now the wall sconce is lit;
	say "The wall sconce catches with a steady amber flame.".

Instead of turning the focusing wheel:
	say "You turn the focusing wheel. Hidden gears engage above you.";
	the dome shutter opens in 2 turns from now.

At the time when the dome shutter opens:
	say "With a low rumble, the iron dome shutters glide apart to reveal the midnight sky!".

At 11:45 PM:
	say "The observatory bell tolls fifteen minutes before midnight.".

Every turn when the time of day is after the eclipse time:
	if the dome aligned is false:
		end the story saying "The eclipse passes while the dome remains misaligned.".

Instead of entering the rail trolley:
	say "You climb aboard the rail trolley.";
	continue the action.

Report going by the rail trolley:
	say "The rail trolley rumbles smoothly along the iron rails.".

Instead of pulling the alignment lever:
	if the player carries the quartz lens:
		now the dome aligned is true;
		say "You seat the quartz lens and pull the lever. The clockwork dome locks onto the eclipse!";
		end the story finally saying "The eclipse is captured in perfect focus.";
	otherwise:
		say "You need the quartz lens from the glass cabinet before aligning the dome.".
