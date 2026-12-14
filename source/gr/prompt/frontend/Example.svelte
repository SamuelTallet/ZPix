<script lang="ts">
	interface ExampleProps {
		value: string | null;
	}

	let { value }: ExampleProps = $props();
</script>

<p>{value}</p>

<style>
	p {
		padding: var(--size-1) var(--size-2);
		font-size: var(--text-lg);
	}
</style>
