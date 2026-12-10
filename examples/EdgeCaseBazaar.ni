"Edge Case Bazaar" by Example Author

Chapter 1 - Raw Inform 6 Interop

Include (-
[ BazaarBonus x;
	return (x * 2) + 1;
];
-).

To decide which number is the bazaar bonus of (N - a number):
	(- BazaarBonus({N}) -).

Chapter 2 - Name Collisions and Reserved Words

The Market Square is a room. "Canvas awnings flutter over crowded stalls."
The Spice Stall is east of the Market Square. "Saffron and cardamom perfume the air."

The iron key is in the Market Square. "A plain forged iron key."
The red iron key is in the Market Square. "A lacquered red iron key."
A thing called bread and cheese is in the Market Square. It is edible. The description is "Wrapped neatly in waxed paper.".
The jar of oil is in the Market Square. "Stoppered with cork."
A thing called the box with lid is in the Market Square. "A lacquered trinket box with a fitted lid."
The cedar chest is a closed openable lockable locked container in the Spice Stall. "Carved cedarwood."
The red iron key unlocks the cedar chest.
The saffron packet is inside the cedar chest. "Sealed in crimson silk."

The merchant is a man in the Spice Stall. "A shrewd trader counting coins."
The ledger 2 is on the counter.
The counter is a supporter in the Spice Stall. It is fixed in place. "Worn cedar planks."

Chapter 3 - Rules and Ending

Appraising is an action applying to one thing.
Understand "appraise [something]" as appraising.

Carry out appraising:
	let V be the bazaar bonus of 4;
	say "The merchant appraises [the noun] at [V] silver pieces.".

After taking the saffron packet:
	say "You secure the prized saffron packet from the cedar chest!";
	end the story finally saying "A successful morning at the bazaar.".
